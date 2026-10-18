# 三组实验执行顺序

## 1. 固定共同输入

在 `configs/dvm.yaml` 中设置 `data.root`、`data.image_root`、`experiments.pretrained_checkpoint`。三个实验共用 metadata、数据划分、图像、评测 Mask 和解码方式。

当前协议：验证集、MCAR 0.5、seed 2024、正常图像、全局类别解码。模型训练种子由顶层 `seed` 控制，评测种子由 `evaluation.seed` 控制，二者独立。

输出使用 `fug_signed_v1`，与旧 `postpretrain_v2` 分离。每次运行都创建新的目录，已有目录（包括空目录）会报错。路径不通过终端参数覆盖。

## 2. 建立两个固定参照

```bash
python evaluate.py --config configs/dvm.yaml --experiment mean
python evaluate.py --config configs/dvm.yaml --experiment tip_direct
```

目的：mean 衡量不依赖样本上下文的填补能力；tip_direct 衡量共同预训练模型的直接重建能力。两者均不进行后训练。

## 3. 联合训练新版 FUG

```bash
python train.py --config configs/dvm.yaml --experiment fug_frozen
```

固定 ResNet50、表格编码器、跨模态编码器、原多模态重建头，以及原 TIP 的 BN/Dropout 状态。表格头从已加载的 TIP 重建头复制初始化，与两个门控一起训练。

- `gate.hidden_dims: [256, 64]`：类别、数值各一个 MLP，类型内各字段共享参数。
- `gate.beta_max: 2.0`：系数范围为 (-2,2)，支持插值与外推。
- `gate.tabular_weight: 0.25`：损失为融合 MTR + 0.25×表格 MTR。
- `adaptation.optim`：Adam，lr=1e-4、weight_decay=0、无 warmup、固定学习率。
- `adaptation.max_epochs: 100`；按 `val/mtr` 早停，patience=10、min_delta=1e-4。

CSV 中 `train/loss` 包含辅助项，`train/mtr` 和 `val/mtr` 是最终融合预测的重建损失。选择 best 使用 `val/mtr`，不混入表格辅助项。

门控末层零初始化时 beta=0，初始融合等于 TIP。表格头从第一步就接受辅助重建梯度，门控直接接受融合重建梯度。训练过程中两者持续共同更新。

## 4. 统一评测并解释变化

```bash
python evaluate.py --config configs/dvm.yaml --experiment fug_frozen
python diagnose_fug.py --config configs/dvm.yaml
```

评测自动读取 `experiments.fug_frozen.output/checkpoints/best.ckpt`。diagnose 在同一输入上计算 TIP-direct、表格专家、多模态专家、最终融合四路预测；后面三路是 FUG 的组成部分，不是新增训练实验。

按以下顺序读输出：

| 顺序 | 文件 | 解释 |
|---|---|---|
| 1 | `analysis.md` / `summary.csv` | 四路整体指标，确认最终融合相对 TIP 的变化 |
| 2 | `gate_by_field.csv` | beta 的均值/分位数、外推比例、逐字段损失差 |
| 3 | `diagnostics.json` | 完整字段指标、checkpoint 路径、TIP tensor 变化列表及前向差异 |
| 4 | `predictions.npz` | 相同 sample_ids、targets、mask、beta 与四路预测，用于逐样本分析 |

`beta_negative_fraction` 与 `beta_above_one_fraction` 是两类外推比例；beta 不表示专家可靠概率。`mixture_minus_multimodal_loss_mean < 0` 表示该字段平均损失改善。`mixture_worse_fraction` 统计单元损失变差比例；少量大改善可与多数单元小幅变差同时出现。

数值 `same_side_error_fraction` 表示两专家误差同号的比例，仅在离线分析中使用真值。类别损失为全局类别空间 NLL，数值损失为标准化平方误差；两者不合成一个跨量纲评测指标。

## 5. 测试集与重复运行

验证集用于选择训练方案和最佳 checkpoint。完成选择后在 YAML 设置 `evaluation.split: test`，同时将三组 `evaluation_output` 和 `diagnostics.output` 改为新的 test 目录，再执行同样评测命令。训练目录和 checkpoint 保持不变。

重训时修改顶层 `seed` 和 FUG 输出目录；保持 `evaluation.seed` 不变即可复用同一评测 Mask。更改 Mask 种子属于另一项评测设定，单独记录。

## 6. 中断恢复

在 YAML 的 `resume` 填写新版 FUG 的 `last.ckpt`，并把 `experiments.fug_frozen.output` 改成新目录，执行原训练命令。保留相同模型、门控、损失、优化器、训练上限和早停配置。旧目录保存原 checkpoint 和历史日志，新目录记录续训过程；新目录不会复制旧 best。

TIP 预训练仍使用无 `--experiment` 的训练命令；其最大 500 轮、warmup/cosine、三项损失由顶层配置控制，FUG 的后训练参数只来自 `adaptation`。
