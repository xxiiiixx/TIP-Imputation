# 预训练 TIP 的六组填补实验

保留原五组 mean、TIP 直接填补、TIP 全部微调、TIP 冻结主干、FUG，新增 `fug_frozen`（固定整个 TIP 的 FUG）。已完成的预训练 checkpoint 是共同起点，不需要重跑预训练。FUG 是候选方法，不能预先宣称有效或新颖。

## 1. 实验目的和训练范围

| `--experiment` | 名称 | 训练范围 | 目的 |
|---|---|---|---|
| `mean` | 均值/众数 | 不训练；数值均值、类别众数来自 train | 简单统计基线 |
| `tip_direct` | TIP 直接填补 | 不训练，使用已有重建头 | 测预训练本身的填补能力 |
| `tip_full` | TIP 全部微调 | 主干与重建头，优化 MTR | 测整体适配是否有效 |
| `tip_frozen` | TIP 冻结主干 | 只更新已有重建头，优化 MTR | 测固定表示上的适配能力 |
| `fug` | FUG | 主干、两个专家头和门控 | 与全部微调组比较候选机制 |
| `fug_frozen` | 固定 TIP 的 FUG | 仅新增表格专家头与门控 | 与 TIP 直接填补比较补充模块的作用 |

TIP 冻结组保留预训练重建头，不随机重置。ResNet50、表格 Transformer、跨模态融合及未使用的预训练专用头均 `requires_grad=False`；每次 Lightning 调用 `train()` 后，它们仍保持 `eval()`，因此 BatchNorm 统计量和 Dropout 模式也固定。优化器只接收重建头参数。

FUG 沿用混合重建、专家辅助和效用监督，首次比较关闭错配增强。原 `fug` 仍不冻结，主要与 `tip_full` 比较。四个训练组都使用同一个原始预训练 checkpoint，不能把全部微调后的权重作为另一个组的起点。

### 新增 FUG 冻结组的边界

`fug_frozen` 固定整个预训练 TIP：ResNet50、表格编码器、跨模态融合、原多模态重建头及未使用的预训练专用头。上述模块参数不更新，始终保持 eval，BN 统计量和 Dropout 状态固定。**只训练新增的 tab_head 与 gate**。表格专家头仍从原重建头复制权重后独立更新，门控新初始化；起点是同一个原始 TIP checkpoint，不接着已训练的 FUG 继续训练。

开关只注入该组的 `gate.freeze_pretrained`，不使用 TIP 的 `freeze_backbone`；TIP 源码、原有三个 TIP 实验、原 FUG 全量组的参数和路径都保持原样。

FUG 损失公式、权重、学习率及图像错配设置保持不变。冻结多模态专家的辅助重建误差不产生梯度，但仍计入既有辅助损失平均；混合重建可训练表格专家和门控，效用监督可训练门控。不把冻结专家的常数损失误认为它仍在学习。选模继续监控最终混合输出的 val/mtr。

主要比较 `fug_frozen ↔ tip_direct`，回答固定 TIP 后可训练补充模块是否有收益；`fug_frozen ↔ fug` 检查是否需要整体适配。TIP 冻结组仍保留原实验含义，但两者可训练部分不同，不能称为等参数量或仅门控不同的对照。

## 2. 所有路径只在配置中设置

只编辑 `configs/dvm.yaml`；命令不需要终端变量、Bash 函数、路径参数或路径覆盖。

| 配置键 | 用途 |
|---|---|
| `data.root`、`data.image_root` | 与预训练一致的 prepared 数据及 RGB 像素 NPY 根目录 |
| `experiments.pretrained_checkpoint` | 实际完成预训练并选定的权重文件 |
| `experiments.tip_full.output` | 全部微调的新训练目录 |
| `experiments.tip_frozen.output` | 冻结主干的新训练目录 |
| `experiments.fug.output` | FUG 的新训练目录 |
| `experiments.fug_frozen.output` | 固定 TIP 的 FUG 新训练目录 |
| 每组的 `evaluation_output` | 该组本次评测的独占目录 |
| `adaptation.optim` | 后训练学习率、权重衰减、Adam 参数及调度 |
| `adaptation.max_epochs`、`adaptation.early_stopping` | 四组共同的后训练上限及早停规则 |
| `evaluation` | 六组共同的 split、Mask、解码与图像协议 |

四个训练组自动评测各自的 `output/checkpoints/best.ckpt`；直接填补读取共同预训练 checkpoint；mean 不加载权重。默认新目录使用 `postpretrain_v2`，实际路径需按服务器调整。配置不支持 `${...}` 路径插值。

**每次训练和评测均要求最终输出目录不存在，即使是空目录也拒绝复用。** 父目录可以存在。程序以 `mkdir(exist_ok=False)` 原子创建目录；已有目录、文件或同名链接触发 `FileExistsError`，在读数据或运行模型前结束，不删除、不覆盖、不自动改名。启动失败也可能留下新目录；检查后在 YAML 中换新路径，不要盲目重复运行。

`evaluation.output` 现在表示独占目录，不再表示 JSON 文件。旧的评测 `--checkpoint`、`--baseline` 参数已移除。不使用 `--experiment` 时，在 YAML 的 `evaluation.checkpoint` 或 `evaluation.baseline=mean_mode` 中选一个，设置新的 `evaluation.output` 后运行评测即可。

## 3. 独立后训练参数及官方依据

核查版本固定为官方 [87c1908](https://github.com/siyi-wind/TIP/tree/87c19085843314262ccc077a86ebb3368d903727)。

| 依据 | 源码事实 | 本项目选择 |
|---|---|---|
| [DVM 配置](https://github.com/siyi-wind/TIP/blob/87c19085843314262ccc077a86ebb3368d903727/configs/config_dvm_TIP.yaml) | 预训练 lr=3e-4、wd=1.5e-6；下游 lr_eval=1e-4、weight_decay_eval=0 | 适配独立采用 lr=1e-4、wd=0 |
| [Evaluator](https://github.com/siyi-wind/TIP/blob/87c19085843314262ccc077a86ebb3368d903727/models/Evaluator.py) | Adam；虽然创建 Plateau scheduler，但直接 `return optimizer`，后续调度器返回代码不可达 | 固定 LR、无 warmup，不照搬预训练 cosine |
| [TIPBackbone](https://github.com/siyi-wind/TIP/blob/87c19085843314262ccc077a86ebb3368d903727/models/Tip_utils/Tip_downstream.py) | 支持 frozen/trainable 主干，新建分类头；DVM 配置默认 frozen | 增加冻结主干组，但保留重建头做 MTR |
| [下游训练入口](https://github.com/siyi-wind/TIP/blob/87c19085843314262ccc077a86ebb3368d903727/trainers/evaluate.py) | 按下游任务验证指标选模；默认验证频率时 patience=10、min_delta=0.0002 | 适配监控 val/mtr，patience=10，min_delta 保留本项目 0.0001 |

官方上述入口是分类下游，不能称为官方发布的“重建后训练”协议。官方冻结代码设置 requires_grad，未在该模型中强制主干 eval；本项目额外固定 BN/Dropout，以便严格解释冻结实验。官方默认 max_epochs=500；本项目保留首次适配 100 轮上限，不冒充官方预算。

```yaml
adaptation:
  max_epochs: 100
  optim:
    lr: 0.0001
    weight_decay: 0.0
    betas: [0.9, 0.999]
    eps: 1.0e-8
    scheduler: none
    warmup_epochs: 0
  early_stopping:
    enabled: true
    monitor: val/mtr
    patience: 10
    min_delta: 0.0001
```

这是有源码依据的起点，不是已验证最优超参。固定 LR 从第一轮开始有效更新，不再有首轮零学习率 warmup。四组先统一这些设置，不给某一组单独调优。预训练三损失、学习率、warmup/cosine 和原早停默认值不变。

`stage=impute` 时，程序用 adaptation 生成实际运行的 optim、trainer.max_epochs、early_stopping，并将有效配置保存。修改后训练参数应编辑 adaptation，顶层 optim 仅用于预训练。非路径的 `--set` 仍支持，但适配键必须写成 `adaptation.optim.lr` 等。主动改为 `scheduler=warmup_cosine` 属于新的实验设置，需同步设置合法 warmup 并记录。

## 4. 先直接评测

在项目根目录、已安装依赖的环境运行。默认 val、MCAR 0.5、seed=2024、global 类别解码、正常图像。

```bash
python evaluate.py --config configs/dvm.yaml --experiment mean
python evaluate.py --config configs/dvm.yaml --experiment tip_direct
```

目的：判断预训练 TIP 在类别和数值字段上是否超过统计基线。只对有真值且被评测 Mask 遮盖的位置评分；输入中这些位置被隐藏，真值只用于监督和评分。每次评测保存的 sample_ids 和 mask 应一致。

## 5. 四组分别训练和评测

```bash
python train.py --config configs/dvm.yaml --experiment tip_full
python evaluate.py --config configs/dvm.yaml --experiment tip_full

python train.py --config configs/dvm.yaml --experiment tip_frozen
python evaluate.py --config configs/dvm.yaml --experiment tip_frozen

python train.py --config configs/dvm.yaml --experiment fug
python evaluate.py --config configs/dvm.yaml --experiment fug

python train.py --config configs/dvm.yaml --experiment fug_frozen
python evaluate.py --config configs/dvm.yaml --experiment fug_frozen
```

四组都热启动共同权重、重新建立优化器；数据、种子、训练 Mask、学习率、最大轮数和选模规则一致。FUG 参数和计算量增加，相同 epoch 不等于相同计算预算。TIP 中未使用的 ITC/ITM 专用头不获得对应目标的更新。

100 是上限。每轮验证一次时，连续 10 次没有超过 1e-4 的有效改善触发早停。best 保存最低 val/mtr，即使改善小于 min_delta 也可能更新；评测加载 best，不加载 last。一次运行内更新 best 是正常 checkpoint 管理；禁止覆盖的是启动另一实验时复用旧目录。

## 6. 填写六行结果

| 模型 | 类别 Accuracy ↑ | 类别 Macro-F1 ↑ | 标准化 MAE ↓ | 标准化 RMSE ↓ |
|---|---|---|---|---|
| mean | 待运行 | 待运行 | 待运行 | 待运行 |
| TIP 直接填补 | 待运行 | 待运行 | 待运行 | 待运行 |
| TIP 全部微调 | 待运行 | 待运行 | 待运行 | 待运行 |
| TIP 冻结主干 | 待运行 | 待运行 | 待运行 | 待运行 |
| FUG | 待运行 | 待运行 | 待运行 | 待运行 |
| FUG 固定整个 TIP | 待运行 | 待运行 | 待运行 | 待运行 |

汇总值来自 metrics.json 的 `categorical_macro_over_fields` 和 `numerical_macro_standardized`。同时报告每字段类别指标及数值原单位 MAE/RMSE，尤其检查四个尺寸字段。不把价格与长度等不同量纲直接平均，不把类别和数值加成未经定义的总分。

冻结组优于直接填补，支持固定表示的头部适配有用；全部微调优于冻结组，支持调整表示有用。相反结果可能与过拟合或优化设置有关，不能单凭一次比较确定原因。FUG 全量版应超过 TIP 全部微调组，才支持继续研究其机制；只超过直接填补不能排除额外训练的作用。

训练验证按行固定 Mask 数量，独立 MCAR 评测按全部已观测单元抽样；val/mtr 与最终填补 MAE/RMSE 不能直接比较。模型间必须统一解码、Mask 和 split。

## 7. 输出、续训和最终测试

训练输出：`config.yaml`、`metadata.json`、`metrics/version_*/metrics.csv`、`checkpoints/best.ckpt`、`checkpoints/last.ckpt` 和正常结束后的 `profile.json`。profile 的 `trainable_parameters` 可确认 TIP 冻结组只训练重建头，FUG 冻结组只训练 tab_head/gate；总参数仍包含冻结模块。

评测输出：`config.yaml`、`metrics.json`、`predictions.npz`，后者保存预测、真值、Mask、样本 ID。NPZ 真值不得作为推理输入。评测 seconds 是脚本测量的整段耗时，不是严格 GPU 内核延迟。

续训时在 YAML 设置 resume 为可信的 last checkpoint，把该实验 output 改为新目录，再使用相同实验命令。命名实验会在设置 resume 后关闭 init_checkpoint。冻结策略、优化器、调度、训练上限和早停配置必须保持一致。新目录的 checkpoint 只管理恢复后的运行，不会自动复制旧 best；保留旧权重和日志，不把新目录文件名误当作全历史最佳。旧预训练权重仍可推理/热启动；旧 warmup/cosine 适配运行不能直接按新的固定 LR 配置恢复。

在 val 上固定方案后，将 evaluation.split 改为 test，把六个 evaluation_output 改成新的测试目录，再运行六条评测命令。四个训练 output 保持原样才能找到相应 best，此时不要重新运行训练命令。多种子或再次运行需要新的配置输出目录。

本轮只安排这六组，不额外展开消融。DVM 完整样本上的人工缺失收益不等于自然缺失性能；单种子、单数据集也不足以证明广泛泛化或论文创新。

## 8. 验证状态

此前五组已在 CPU 合成数据上实际验证：真实 ResNet50、缩小的 Transformer（dim=16、各 1 层），三个适配组各训练 2 轮，五组评测均完成；冻结组只有重建头更新，主干参数与 BN buffer 不变，优化器参数集合正确，五组 Mask/样本 ID 一致。重复训练/评测目录均报错，旧结果内容不变。Python 语法和配置解析通过。该检查不是默认规模性能实验，也不是实际预训练复现；真实 DVM、用户权重与 GPU 未在本地验证，不填写真实实验分数。临时测试脚本不进入项目。

新增组已通过 CPU 合成检查（真实 ResNet50、dim=16/各 1 层 Transformer）：两轮 Lightning 训练、保存/加载和评测成功。逐张量确认全部 TIP 权重（含原多模态重建头）和 BN 状态未变；独立反向检查确认只有 tab_head/gate 更新，固定专家预测不变。原有五组有效配置逐项一致，原 FUG 全量版的状态、训练模式及损失数值一致。与 TIP 直接评测的 Mask/样本 ID 一致。临时测试不提交，不把合成检查当作 DVM 性能证据。

## 9. 不重新训练：FUG 分支诊断

当 FUG 冻结版劣于 TIP 直接填补时，先运行只读诊断，不修改 TIP、门控或训练损失。

只在 YAML 设置 `diagnostics.output` 为不存在的新目录。权重复用 `experiments.pretrained_checkpoint` 和 `experiments.fug_frozen.output/checkpoints/best.ckpt`，评测协议复用 evaluation。没有新的命令行路径参数：

```bash
python diagnose_fug.py --config configs/dvm.yaml
```

脚本读取 checkpoint 中真实保存的冻结配置，不把当前 YAML 的冻结开关当成训练事实。比较所有原 TIP 参数及 BN buffer，并在同一批输入、同一评测 Mask 下比较 TIP-direct 与 FUG 内部多模态专家的预测。四路输出分别为 tip_direct、tabular、multimodal、mixture；全部使用现有评测指标与解码规则，不训练或修改权重。

输出目录保存：
- `diagnostics.json`：一致性检查、四路逐字段/汇总指标、门控统计和协议。
- `gate_by_field.csv`：逐字段多模态权重均值/分位数、表格专家更优比例、两种专家更优情形下的平均权重、混合相对多模态专家的误差变化。
- `predictions.npz`：四路预测、实际多模态权重、原 sigmoid 权重、逐单元误差、真值、Mask 与样本 ID。
- `config.yaml`：本次调用配置。

`fixed_tip_verified=true` 要求 checkpoint 的 freeze_pretrained 为真、全部 TIP 状态精确一致、两类预测在配置容差内一致。否则先检查 changed_tip_tensors、权重来源及冻结配置；脚本仍输出诊断结果，不把不一致的运行误判成门控失败。

门控权重越大表示越依赖多模态专家。专家优劣按当前训练误差判定：类别全局 NLL、数值标准化平方误差；它不是类别 Accuracy 或数值 MAE。仅在评测 Mask 上统计；没有相应样本的条件均值为 null/CSV 空值。真值只用于离线诊断，不参与门控预测。若 checkpoint 使用 fixed_weight，统计实际固定权重，同时保存原 sigmoid 权重供核对。

不在外部 YAML 修改 gate.fixed_weight 来模拟专家输出：模型按 checkpoint 恢复，这不一定改变推理设置。诊断入口显式读取各分支。已有诊断目录会报错，需在 YAML 换新路径，不覆盖已有评测或训练产物。

该入口需要同时载入 TIP 和 FUG，显存比单模型评测略高；显存不足时仅在 YAML 降低 data.batch_size，并记录该配置。
