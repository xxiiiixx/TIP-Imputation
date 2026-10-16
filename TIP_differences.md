# 与官方 TIP 的差异及本轮处理

核对版本：[siyi-wind/TIP](https://github.com/siyi-wind/TIP/tree/87c19085843314262ccc077a86ebb3368d903727)，commit `87c19085843314262ccc077a86ebb3368d903727`。本轮重新读取该版本源码，沿用上一轮项目，不重新设计方法。官方已经使用 PyTorch Lightning 1.6.4，本项目是提取核心并迁移至 2.5.0.post0。

## 1. 已确认保留的预训练算法行为

| 模块 | 官方实现与当前一致的行为 | 不能随意替换的原因 |
|---|---|---|
| 图像编码器 | 随机初始化、可训练 ResNet50；输入 128×128，保留 `[B,2048,4,4]` 空间特征 | 冻结/ImageNet 初始化会改变基线；只缓存池化特征会丢失融合所需网格 |
| 投影头 | Linear–ReLU–Linear，两层均有 bias，无 BN；图像 2048→2048→128，表格 512→512→128 | 对应官方 lightly 1.2.22；不能套用其他版本带 BN 的投影头 |
| 表格编码 | 4 类别+13 数值；类别共享 offset 词表，数值共享 Linear(1,512)；CLS/MSK/列 embedding | 按字段独立 MLP 或分类头不是同一模型 |
| Transformer | 表格/融合各 4 层、512 维、8 heads、MLP ratio 4；pre-norm 残差 | 融合依次执行 self-attention、cross-attention、FFN，最后 LayerNorm |
| Mask attention | masked key 对其他 query 不可见，自己的对角连接保留，填入 -1e9 | 普通 key_padding_mask 会连自身连接也删掉 |
| 训练数据视图 | 实际第二图像视图以 0.95 概率增强；ITC 表格 corruption=0.3；MTR special mask=0.5、random replacement=0 | 原 Dataset 的“不增强第一表格视图”注释与实际调用不符，以执行代码为准 |
| 图像增强 | ColorJitter→灰度→GaussianBlur→RandomResizedCrop→水平翻转；RGB/255，无 ImageNet 标准化 | 保留 Albumentations 1.3.1 路径和默认参数，不改为另一套增强实现 |
| ITC | 双向 CE 各 0.5，L2 normalize 后相似度 /0.1，batch 对角为正样本 | 车型标签不参与正负对构造 |
| ITM | 相似度 softmax+1e-4，对角置零；B 正对+2B 负对，二分类 CE | 负对比例及困难采样分布均保留 |
| MTR | 类别全局 softmax，`-log(p+1e-8)`；数值 MSE；两类分别按 masked 数量平均再除 2 | 与每列局部 softmax、普通 CE 或所有字段统一平均不等价 |
| 总损失与优化 | 默认 `(ITC+ITM+MTR)/3`；Adam lr=3e-4、wd=1.5e-6；10 epoch warmup，cosine 至 500 | 官方 YAML 中 anneal_max_epochs=200 未控制实际 anneal 分支，不能据此误改终点 |
| 验证前向 | 未增强图像、原表格用于 ITC/ITM；掩码表格用于 MTR | 验证不能误用训练 corruption 表格 |

源码对应：`models/Tips/TipModel3Loss.py`、`models/Tip_utils/Tip_pretraining.py`、`models/Tip_utils/Transformer.py`、`utils/clip_loss.py`、`utils/reconstruct_loss.py`、`datasets/ContrastiveReconstructImagingAndTabularDataset.py`、`trainers/pretrain.py`、`utils/utils.py`、`configs/config_dvm_TIP.yaml`、`configs/dataset/dvm_all_server_reordered.yaml`。

## 2. 本轮修正

| 项目 | 官方 / 上一轮实现 | 本轮处理与理由 | 优缺点、训练影响 |
|---|---|---|---|
| 末尾训练 batch | 官方默认 `drop_last=False`；上一轮一律丢弃尾批以规避 ITM 单样本 | **恢复官方：不丢弃尾批**。只有 pretrain 尾批恰好 1 条时明确要求调整 batch_size | 保留全体样本，恢复实际 batch 数；会改变上一轮丢弃尾批时的训练轨迹。代价是不能静默处理单样本 ITM，也不偷偷重采样 |
| 预处理展示 | 上一轮只有脚本 | 新增顺序 Notebook；仅把原 raw 流程抽成可共享步骤，输入输出协议不变 | 易检查中间结果，CLI 与 Notebook 不易分叉；增加 Notebook 交互入口，不改变默认参数 |
| 说明与入口 | 注释不足，部分导出脚本在 import 时执行 | 补中文 Docstring/shape/关键例子，导出脚本加 main 保护；拆开密集语句；拒绝同时指定热启动和续训 | 提高可读性，命令行行为不变；不增加框架和依赖层 |

## 3. 保留的合理简化与明确偏离

| 差异 | 官方实现 | 当前实现 / 修改原因 | 优点 | 缺点与是否影响结果 |
|---|---|---|---|---|
| 工程框架 | Hydra、WandB、多数据集/算法分派、分类任务 | 单 YAML+argparse、CSVLogger，仅 DVM 预训练/填补 | 减少依赖和调用层级 | 失去在线看板和其他任务；不直接改变三损失公式 |
| ResNet/调度依赖 | bolts ResNet 与 scheduler；lightly 投影 | torchvision 空间编码器与显式投影、闭式 scheduler | 不引入两套额外包 | 同权重空间输出和调度数值已对照；库版本/硬件仍可能影响数值轨迹 |
| 优化器参数组 | 7 个同超参参数组 | 一个同超参参数组 | 简化训练代码 | 无逐组 LR 差异，更新公式等价；官方 optimizer state 不能直接 resume，本项目 checkpoint 可以 |
| 无用图像视图 | 先生成第一增强视图，TIP loss 实际只用第二视图 | 不生成未参与损失的视图 | 减少 CPU 增强开销 | 改变随机数消费顺序；同 seed 不保证相同增强序列，分布不变 |
| 负样本 / 字段采样 | ITM 逐行 multinomial；字段用 Python random.sample | ITM 向量化 multinomial；字段用 NumPy 无放回采样 | 避免逐行 GPU 同步，逻辑简短 | 分布/数量相同，RNG 路径不同；不能承诺逐 bit 复现 |
| 验证 mask | Dataset 每次访问重新随机 mask | 按 val_seed+行号固定 | 验证集遮盖位置可重复，模型选择更易比较 | 验证损失、best checkpoint 选择可能不同；ITM 负对仍随机，验证 loss 并非完全固定 |
| 缺失安全 | 官方通常先清洗为完整表；embedding 后替换 MSK | 先清零隐藏值再 embedding，随后用同一个 MSK；自然缺失单独标记 | NaN/非法 ID 不进入嵌入，避免隐藏真值影响输入 | 对官方合法 masked 输入计算等价；有自然缺失时属于扩展协议 |
| Mask 数量 | 完整表每行 round(17×0.5)=8；corrupt int(17×0.3)=5 | 完整表相同；有自然缺失时只从已观测字段采样 | 不把未知值当监督真值 | 不完整行的数量变少；不能称为官方完整数据训练协议 |
| 采样边际 | 各 Dataset 用自身 split 的边际 | 所有替换值只来自 train 已观测值 | 不利用验证/测试统计 | 默认验证 ITC 不读取 corrupt，所以这项在当前验证前向无直接影响；自然缺失改变可采样集合 |
| 空 mask 损失 | 某一类型零个 mask 会 0/0 | 该类型项设 0，总项仍除 2 | 小样本/列缺失评测不出现 NaN | 只改变官方未定义边界，不改非空情况 |
| 检查点与早停 | 官方固定预算并保存最后 epoch | 默认按 val/mtr 保存 best 并早停，同时保留 last；可关闭早停 | 选模直接对应重建，可减少平台期训练 | 实际训练预算不同；官方固定轮数对照需关闭早停并使用 last，不能与 best 混比 |
| 在线分类器 | 单独训练分类器，在骨干 no_grad/eval 下取特征 | 删除 | 降低无关计算与依赖 | 不修改骨干损失，但 RNG 消费、运行耗时和分类日志不再相同 |
| 单设备 | 官方可按 GPU 数使用多设备 | 当前标准路径 1 个设备，保留此限制 | 对比负对范围清楚 | 不能冒充分布式等价；梯度累积不等于扩大 ITC batch |
| .npy 读取 | np.load(..., allow_pickle=True) | 仅普通 uint8 HWC3 像素，allow_pickle=False | 格式明确，无 pickle 必要 | 不兼容特征数组/其他布局；实际用户数据尚未提供，不能声称已经对齐 |
| JPG 转换 | plt.imread(JPG) 后 np.save | PIL 显式 RGB 后 np.save，不预先 resize | 免 matplotlib 依赖；每轮免 JPEG 解码 | npy 占更多磁盘；灰度/CMYK 显式转 RGB 与默认源解码可能不同，需审计 |
| 填补适配 | 原 TIP 默认三损失预训练 | `stage=impute` 单独用 MTR，图像只 resize | 保留颜色目标，直接对齐填补 | 属于任务适配而非原版 TIP；TIP/FUG/去图像对照必须用相同适配预算 |
| 类别解码 | 重建头在全局类别空间预测 | 评测默认 global；实际填补 CSV 使用 legal 切片 | global 保留官方行为，legal 保证字段有效类别 | legal 会改变准确率；不同方法必须使用相同评测解码策略 |

## 4. 数据预处理的必要差异

官方 `data/create_dvm_dataset.ipynb` 在 split 前拟合非物理字段统计/类别编码，并对物理字段进行同车型补值、人工修正、±50 jitter；随后按 split 局部标准化尺寸。它是面向原论文分类任务的数据处理，不宜直接把这些预填目标当作真实缺失恢复的观测答案。

| 步骤 | 当前 raw 协议 | 优点 | 代价 / 结果影响 |
|---|---|---|---|
| 缺失清洗 | 保留前期两次 dropna，关联尺寸后对 17 个输入字段执行完整样本删行，再按车型计数筛选 | 建立原始目标完整、人工遮盖可评分的实验集 | 额外删行不同于官方，减少样本并可能改变车型分布，结果不能与 v2 直接比较 |
| 类别与标准化 | split 后仅 train 拟合词典/均值/样本标准差 | 避免验证/测试统计泄漏，可恢复数值原单位 | 数值尺度/类别数可能改变；OOV 排除监督并统计，覆盖率下降 |
| 物理尺寸 | 不按车型补值、不加 jitter；缺失、非正数和非法尺寸导致整行删除 | 保留真实观测目标 | 失去不完整广告中其他字段的信息，不能直接对比官方预填尺寸结果 |
| 二次分层 | 用打乱后的 ID 顺序 `.loc[rest]` 获取标签 | 修正标签与样本错序 | split 成员可能不同，即使 seed 相同 |

前期删行已恢复；训练集拟合统计量和尺寸不制造真值的路线保留，**不恢复会引入泄漏或人为真值的步骤**。若目标是同数据比较官方算法，保留 `prepare.py --source official` 导入已存在的官方导出，数值不重算。该模式无原始单位、无法撤销上游处理，且早期 full CSV 不含四个尺寸字段，不能独立核实这四列的行对齐。raw 与 official 不可混成同一个实验协议。

## 5. 验证与交付边界

上一轮验证涵盖官方核心输出/梯度、Loss、ResNet 网格与 LR 公式、隐藏值不泄漏、raw/official 导入；Notebook 在合成原始 CSV/JPG 上从头执行，并与 CLI 输出比较。随后实际运行合成数据 Lightning 训练、评测及自然缺失导出。测试代码、日志、合成数据和权重均不进入交付包。

真实 DVM、用户实际 `.npy`、GPU 和官方完整训练环境未提供；上述检查不能替代真实 DVM 复现，也不能证明 FUG 优于 TIP。候选路线与上一轮相同，本轮没有新增科研机制。

## 历史：v2 样本数量修正

上一版没有执行前期 dropna，且未将 Predicted_viewpoint 带入第一次清洗，导致车型数量筛选的输入集合不同。本次对齐官方 notebook cells 7–12 的清洗范围/顺序，输出逐阶段计数；模型、Loss、Mask、训练配置未改。

保留的边界差异：原官方在全数据标准化之后二次 dropna；当前在原始数值转换后 dropna，将标准化留给 train。若基础数值全局为常数，官方除零可使整列 NaN，而本项目使用 std=1，不故意复现这一退化。原官方非法 Engine_size 字符串可能直接抛错，当前转为缺失并在第二次清洗删除。v2 后续尺寸采用左连接且不补值/抖动，因此当时称为“恢复前期样本清洗”，不是完全恢复官方所有预处理。

协议名升级用于阻止旧 metadata/checkpoint 混用。真实 DVM 数量需重跑确认，不硬编码 286 类或任何广告总数。

## 当前：v3 完整样本实验

按用户要求，`raw_complete_case_train_only_v3` 在关联尺寸后删除任一输入字段缺失的广告。空白类别、数值 ±inf、尺寸≤0和无法解析的尺寸均不作为有效目标。车型最低广告数在全部删行后计算；保留原有两次基础清洗与 viewpoint 检查，不恢复之前已删除的广告。

只修改数据选择和默认输出目录；模型、Loss、Mask、训练超参不变。训练集拟合词表/标准化的规则不变，因此验证/测试 OOV 仍按无可用监督处理并统计，不能称为全部编码单元均可评分。已有官方导出导入路径不变；它无法辨别哪些尺寸曾被人工填补，不属于 v3 完整原始观测协议。

默认 `data.root=datasets/dvm_complete_v3`、`output=runs/tip_complete_v3`，从头预处理和预训练，禁止与 v2 checkpoint 混用。人工缺失只评价这个筛选后群体；要检验删除不完整训练行是否有益，需固定相同测试广告和人工 mask，再比较两种训练集，而非直接比较两个重新划分的分数。

## 验证重建损失选模与早停

基于 main `c4e72d4` 更新，保留用户服务器路径、Notebook 已执行输出及 train.py 新增注释。该 Notebook 记录 169,186 广告/282 车型，train/val/test 为 67,674/16,919/84,593，全部类别 OOV 计数为 0；这是用户提交的运行记录，不是本次环境重跑结果。

此前仅按 val/loss 保存 best，没有 EarlyStopping。现在默认以已有 val/mtr 选模并早停（patience=50 次验证、min_delta=1e-4、mode=min），仍保留最多 500 轮和原 cosine 终点。两参数仅为初始实验设置，未证明最优。训练损失及模型没有修改；门控适配也监控最终融合预测的 mtr，排除辅助项对选模尺度的影响。

使用 Lightning 原生回调，在验证结束检查，并由 checkpoint 保存恢复计数。新版续训禁止静默改变早停配置；旧 checkpoint 无早停历史时从恢复后的验证开始。best 按严格最低指标保存，early stopping 则使用 min_delta 判断改善；末次权重不自动回退至 best。固定 500 轮对照的命令及旧 checkpoint 迁移限制见 README。

本轮缺少 PyTorch/Lightning 与真实训练日志，只验证配置、回调接线及 Python 语法，并核对 Lightning 2.5.0.post0 官方回调源码；没有运行 GPU/DVM 训练，也没有验证这组耐心值能否避免过早停止。

## 当前：五组填补实验与独立后训练参数

本次仅增加冻结主干实验及必要配置/输出保护，不修改预训练结构、三损失或 Mask。当前执行组限定为 mean、TIP 直接填补、TIP 全部微调、TIP 冻结主干、FUG，见 [EXPERIMENTS.md](EXPERIMENTS.md)。

重新核查官方 `configs/config_dvm_TIP.yaml`、`models/Evaluator.py`、`models/Tip_utils/Tip_downstream.py`、`trainers/evaluate.py`，仍固定同一官方 commit。官方 DVM 下游 Adam 使用 lr_eval=1e-4、weight_decay_eval=0。Evaluator 实际直接返回 optimizer，因此已创建的 ReduceLROnPlateau 未注册；本项目后训练据此采用固定学习率、无 warmup。预训练保持原 warmup/cosine。参数独立放在 adaptation，三组后训练默认共用；100 轮上限、MTR 目标与 val/mtr 选模是本项目填补协议，不是官方分类协议的完整复现。

官方冻结主干并新建分类头；本项目冻结组保留既有重建头，仅训练该头，并额外固定主干 eval 模式以防 BN 状态改变。优势是能隔离头部适配收益，代价是主干不能适应新目标；是否优于全量微调需实测。冻结组优化器只接收可训练参数，不兼容全量优化器状态的直接 resume；旧预训练权重仍可严格加载用于热启动或推理。

命名实验自动读取 YAML 的初始化和输出路径，不再需要终端路径变量。评测 output 改为独占目录，旧 --checkpoint/--baseline 参数迁移到配置；训练/评测均拒绝已有目录，resume 同样需要新目录。单次 fit 内正常更新 best 不受影响，新目录也不自动复制旧 best。所有既有实验结果保留。临时验证代码不提交，真实 DVM 性能尚未在本次环境验证。

