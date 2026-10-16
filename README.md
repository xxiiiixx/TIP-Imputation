# TIP-Imputation

基于官方 TIP 的 DVM 图像辅助表格填补项目。沿用上一轮技术路线：**ResNet50 + 表格 Transformer + 跨模态融合 + ITC/ITM/MTR 预训练**，随后独立执行数值/类别填补适配。预训练模型与优化超参保持原样，填补适配使用独立配置；不含 Hydra、WandB、其他数据集或下游分类任务。

官方来源：[siyi-wind/TIP](https://github.com/siyi-wind/TIP/tree/87c19085843314262ccc077a86ebb3368d903727)。逐项差异、原因和优缺点见 [TIP_differences.md](TIP_differences.md)；保留的候选方法见 [METHOD.md](METHOD.md)。

预训练已完成时，请直接阅读 [六组填补实验手册（EXPERIMENTS.md）](EXPERIMENTS.md)：原五组 mean、TIP 直接填补、全部微调、冻结主干及 FUG，并新增固定整个 TIP 的 `fug_frozen`。路径由程序直接读取 YAML，后训练参数集中在 `adaptation`，不需要终端路径变量。

## 文件与阅读顺序

| 文件 | 内容 |
|---|---|
| `preprocess_dvm.ipynb` | 从原始 CSV/JPG/NPY 到训练输入的分步预处理，建议首先阅读 |
| `prepare.py` | Notebook 与命令行共用的数据清洗、划分、编码、保存函数 |
| `data/dvm.py` | 逐图 NPY 加载、Mask、增强与 LightningDataModule |
| `models/blocks.py` | 字段编码、自注意力、跨模态融合、重建头 |
| `models/losses.py`、`models/tip.py` | 官方核心 Loss、Lightning 预训练/适配 |
| `models/imputer.py` | 上一轮 FUG 候选原型，与 TIP 主体隔离 |
| `train.py`、`evaluate.py`、`impute.py` | 训练、人工缺失评测、自然缺失导出 |
| `common.py`、`configs/dvm.yaml` | 配置读取、checkpoint 加载及集中参数 |
| `tools/` | 必要的图像转换、全量数据检查和官方权重导入 |

本轮交付已移除临时测试、合成数据生成器、调试/诊断脚本、运行日志和大篇幅研究材料；不包含数据、权重或缓存。代码说明保留输入输出、Tensor Shape 和关键逻辑，不逐行解释基础语法。

## 环境

使用 Python 3.12，核心依赖已固定。实际验证使用 PyTorch 2.5.1 CPU、torchvision 0.20.1、Lightning 2.5.0.post0。

```bash
python -m venv .venv
# Linux/macOS；Windows 使用 .venv\Scripts\activate
source .venv/bin/activate
python -m pip install -r requirements.txt
# Notebook 编辑/运行环境单独安装
python -m pip install jupyterlab
jupyter lab preprocess_dvm.ipynb
```

仅 CPU 时可先安装 CPU wheel，再安装其余依赖：

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

GPU 请使用与驱动匹配的 PyTorch wheel。未做 GPU 验证。无需安装 lightly/bolts，等价投影与调度逻辑已直接写在模型中。

## 数据准备

当前 raw 流程只保留 **17 个输入字段全部完整**的广告：保留官方前期两次 dropna（包括 viewpoint），关联四个物理尺寸后删除任一输入缺失的行，最后按剩余广告数筛选车型≥100。尺寸≤0、无法解析或非有限数值，以及空白类别，均按缺失处理。Notebook/CLI 输出每阶段广告数、车型数和减少数量，metadata 同时记录。

数据协议为 `raw_complete_case_train_only_v3`。默认数据目录改为 `datasets/dvm_complete_v3`，预训练输出改为 `runs/tip_complete_v3`，避免覆盖上一版；模型、Loss、Mask 和优化参数不变。这是完整样本上的人工缺失实验，**不同于官方的数据处理，也不同于保留自然缺失的 v2**；删除可能改变车型分布，分数不能直接作为相对 v2 的性能提升。

**更新后请重启 Notebook 内核，从第一个单元格重跑，并重新预训练。** 不要混用旧 metadata、索引或 checkpoint。本次没有实际 DVM 表，删除后的广告数/车型数及性能必须由真实运行确认，不能承诺等于官方。

在 `configs/dvm.yaml` 修改三个路径：`prepare.raw_root`、`data.image_root`、`data.root`。默认结构：

```text
datasets/DVM/
├── tables_V2.0/
│   ├── Ad_table.csv
│   ├── Price_table.csv
│   ├── Image_table.csv
│   └── Ad_table (extra).csv
└── resized_DVM/<文件名前四段>/<Image_name>.jpg 或 .npy
```

从项目根目录打开 **`preprocess_dvm.ipynb`，按顺序执行全部单元格**。它展示输入表、缺失情况、划分比例、词典/标准化统计、样本索引、图像 shape/dtype，以及 Dataset 最终接收的输入。先执行前期两次 dropna，再关联尺寸并删除不完整输入，最后筛选车型；只在 train 拟合统计量，不按车型补目标、不加尺寸 jitter。

不使用 Notebook 时，同一流程的命令为：

```bash
python prepare.py --config configs/dvm.yaml --source raw
python tools/convert_images.py --prepared datasets/dvm_complete_v3 --image-root datasets/DVM/resized_DVM
python tools/inspect_data.py --config configs/dvm.yaml
```

图像转换只补齐缺少的 NPY，并检查已有 NPY。它是 **uint8 `[H,W,3]` RGB 像素**，不是预计算 ResNet 特征；训练中仍用可训练 ResNet50 获取空间网格。默认输入 128×128，视觉特征 `[B,2048,4,4]`。已有 CHW、浮点或特征数组不会被猜测性转换。

准备目录保存：`metadata.json`，以及 train/val/test 各自的 `*_values.npy`（float32 `[N,17]`）、`*_observed.npy`（bool 同形状）、`*_manifest.csv`（sample_id,image_npy）。类别在前 4 列，数值在后 13 列；类别 ID 为每列局部编码，模型内部再加 offset。

原始字段完整不等于编码后所有单元都可监督：验证/测试仍可能出现训练词表外类别（OOV），这些位置设置 `observed=False`，数量写入 metadata。不会利用验证/测试词表，也不会静默删除 OOV 行。这些单元没有可用监督答案，不能算作评测成功；填补导出也只能输出训练词表中的类别。数值逆变换恢复原单位，但存在 float32 舍入。

若已有官方导出，可使用原有导入功能，保持其数值不变：

```bash
python prepare.py --config configs/dvm.yaml --source official --official-dir datasets/DVM/features --set data.root=datasets/dvm_official
python tools/inspect_data.py --config configs/dvm.yaml --set data.root=datasets/dvm_official
```

所需文件：每个 split 的 `*_ids_all_views.pt`、`*_paths_all_views.pt`、`dvm_full_features_*_noOH_all_views.csv`、`dvm_features_*_noOH_all_views_physical_jittered_50_reordered.csv`，以及 `tabular_lengths_all_views_physical_reordered.pt`。仅加载可信 PT/checkpoint。之后训练/评测也必须指定相同 `data.root`。

官方导入不能撤销原来的预填补/统计处理，不能恢复原物理单位；它与 raw 协议不是同一数据基准，不应混表比较。

## Notebook 完整性断言失败

若 `frame[fields].notna().all().all()` 失败，说明清洗返回表仍有缺失。v3 的 `merge_tables` 已在返回前对这 17 列执行 `dropna`；优先检查旧内核缓存和脚本/Notebook 混用，不能仅凭异常确定原因，也不要删除断言或在 Notebook 末尾重复清洗绕过它。

先同步整个项目，再重启内核并从第一个代码单元执行。Notebook 会重新加载 `prepare.py`，显示实际源码路径和 `raw_complete_case_train_only_v3` 协议；请检查路径确实属于当前项目。清洗计数最后应有“完整样本清洗”和“完整样本筛选车型”两行。

若仍失败，请保留报错中各字段缺失数，以及源码路径、协议和完整阶段计数。后续划分/编码/保存暂不执行，避免使用旧 frame。

## 训练与评测

只在 `configs/dvm.yaml` 设置路径。预训练仍使用顶层 optim/trainer/early_stopping：Adam 3e-4、warmup/cosine、最多 500 轮。已有预训练权重不必重训。

```bash
# 仅在需要新的 TIP 预训练时执行；先在 YAML 设置不存在的 output。
python train.py --config configs/dvm.yaml

# 六组实验中的两组不训练。
python evaluate.py --config configs/dvm.yaml --experiment mean
python evaluate.py --config configs/dvm.yaml --experiment tip_direct

# 四组适配都从 experiments.pretrained_checkpoint 开始。
python train.py --config configs/dvm.yaml --experiment tip_full
python evaluate.py --config configs/dvm.yaml --experiment tip_full
python train.py --config configs/dvm.yaml --experiment tip_frozen
python evaluate.py --config configs/dvm.yaml --experiment tip_frozen
python train.py --config configs/dvm.yaml --experiment fug
python evaluate.py --config configs/dvm.yaml --experiment fug
# 新组：固定整个 TIP（含多模态重建头），只训练表格专家头和门控。
python train.py --config configs/dvm.yaml --experiment fug_frozen
python evaluate.py --config configs/dvm.yaml --experiment fug_frozen
```

后训练使用独立的 `adaptation`：默认 Adam lr=1e-4、weight_decay=0、固定学习率且无 warmup、最多 100 轮、val/mtr 早停 patience=10。学习率/优化器设置参考官方 DVM 分类下游的实际代码；MTR 适配与 100 轮预算是本项目协议。源码依据与差异见 [实验手册](EXPERIMENTS.md#3-独立后训练参数及官方依据)。填补阶段修改 adaptation，而非顶层预训练 optim。

`tip_frozen` 冻结图像、表格及融合主干，只训练预训练已有的重建头；主干持续处于 eval 模式，BN 统计量也不更新。原 `fug` 仍全量适配，与 tip_full 比较，关闭图像错配增强。新增 `fug_frozen` 使用 FUG 子类内的独立冻结开关，固定整个 TIP（包括原多模态重建头），只训练 tab_head/gate；主要与 TIP 直接填补比较。TIP 代码及已有实验设置不变。未新增算法模块。

`--experiment` 选择六组之一；每组的训练 output 和 evaluation_output 都从 YAML 读取。评测自动加载对应训练目录的 best.ckpt。独立评测其他权重时，不传 experiment，在 YAML 直接设置 evaluation.checkpoint 或 evaluation.baseline（二选一）及 evaluation.output。旧的评测 --checkpoint/--baseline 参数已移除；evaluation.output 现在是目录。

**训练及评测输出目录已存在时直接报错，即使为空也不复用。** 父目录可以存在。不会覆盖旧结果、自动删除或添加编号；失败运行留下的目录同样受保护。单次训练内 best 的正常更新不受影响。

所有训练保持按 val/mtr 选模；最低值保存 best，早停 min_delta 决定是否重置等待计数，两者不同。评测 best，last 仅供续训。预训练仍保留原来的 patience=50；适配独立采用 patience=10。默认每轮验证一次，patience 按验证次数计算。val/mtr 是类别与数值重建误差的混合损失，不是原单位 RMSE。

续训只在 YAML 填写 resume，并使用新的输出目录，禁止复用旧目录。命名实验会自动关闭 init_checkpoint；非命名训练需自行确保二者不同时设置。优化器、冻结范围、训练上限及早停设置须与 checkpoint 一致；旧适配的 warmup/cosine 不能直接恢复成新固定 LR。新目录不会自动复制旧 best，应保留此前权重与选模记录。

## 评价指标与输出

默认在 val 上开发。最终冻结方案后，在 YAML 将 split 改为 test，并为六组指定全新的 evaluation_output，再运行六条评测命令；训练 output 保持不变，不重新训练。

指标仅在有真值且被人工遮盖的单元计算。类别逐字段 Accuracy/Macro-F1；数值逐字段原单位 MAE/RMSE，跨字段只平均标准化误差。global/合法区间 legal 解码必须统一，legal 不意味着新的独立分类头。当前仅安排 MCAR 的六组主比较，不展开 MAR/MNAR 或额外消融。

训练保存 config/metadata、CSV 日志、best/last checkpoint 和 profile；profile 包括总参数、可训练参数、耗时、峰值显存及选模信息。每个独占评测目录保存 `config.yaml`、`metrics.json`、`predictions.npz`（预测、真值、Mask、样本 ID）。本轮不修改自然缺失导出与数据预处理工具；实验输出覆盖保护针对 train.py/evaluate.py。

## 验证与限制

此前五组实验变更已在 CPU 合成数据上通过实际训练/评测检查：真实 ResNet50、缩小的 Transformer，三组适配各 2 轮、五组评测、冻结参数与 BN 不变、固定 LR、相同评测 Mask，以及拒绝复用输出目录。此检查不能替代默认规模 DVM 实验；以下保留历史验证范围。

上一轮完成核心数值对照、前向/反向、数据处理检查、合成原始 CSV/JPG 的 Notebook 逐单元执行及与 CLI 输出一致性检查、Lightning 短训练、填补评测和导出。Notebook 代码在同一 IPython 会话依次执行；当前环境不允许启动 Jupyter TCP 内核，未验证浏览器交互界面。按要求不交付测试代码与详细报告。

实际 DVM/用户 NPY、真实官方 checkpoint 和 GPU 未提供，尚未验证真实数据上的训练结果或方法收益。FUG 仍有新颖性重合风险，本轮不作提升声明。

仅支持单设备；ITM 每批至少两条样本，保留官方末尾小批次，末批恰好 1 条时请调整 batch_size。小规模短跑须满足 `trainer.max_epochs > optim.warmup_epochs`。完整多 worker 随机数消费不保证逐 bit 重放。正式训练前先短跑测量资源，不从合成 CPU 时间估算 500 epoch 成本。

本次完整样本修改通过合成表验证：部分/全部尺寸缺失、非法尺寸、基础字段缺失、空白类别、删行后车型阈值、阶段计数、固定种子划分、训练集统计、OOV 和保存后的图像索引对齐。全部 Python 与 Notebook 代码单元通过语法检查。本轮环境缺少 PyTorch，验证直接执行实际源码中的预处理函数，未重跑完整 Notebook、模型训练或真实 DVM；不能据此声称性能提升。

## 仓库协作

本项目位于独立仓库 `xxiiiixx/TIP-Imputation`；安装、Notebook 与训练命令均从仓库根目录执行。

模型/训练代码修改使用独立分支和 PR；纯文档及配置说明可按授权直接提交 main。记录修改动机、实际验证及未运行项。真实 DVM 的阶段计数和指标需实际运行后记录；数据、权重、环境与运行产物留在本地，已由本目录 `.gitignore` 排除。



