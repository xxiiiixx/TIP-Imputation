# TIP baseline 执行顺序

## 1. 固定共同输入

在 `configs/dvm.yaml` 中设置 `data.root`、`data.image_root`、`experiments.pretrained_checkpoint`。两个评测实验共用 metadata、数据划分、图像、评测 Mask 和解码方式。

当前协议：验证集、MCAR 0.5、seed 2024、正常图像、全局类别解码。训练种子由顶层 `seed` 控制，评测种子由 `evaluation.seed` 控制，二者独立。

每次运行都创建新的目录，已有目录（包括空目录）会报错。路径不通过终端参数覆盖。

## 2. 准备 TIP 权重

若已有共同 TIP checkpoint，可跳过本节。否则依次执行：

```bash
python prepare.py --config configs/dvm.yaml
python train.py --config configs/dvm.yaml
```

`prepare.py` 生成表格、观测 Mask、manifest 与 metadata；`train.py` 按 `loss.weights` 训练 ITC/ITM/MTR，最多 500 轮，按 `val/mtr` 早停并保存 best。

输出目录由顶层 `output` 指定，产物为 `config.yaml`、`metadata.json`、`metrics/version_0/metrics.csv`、`checkpoints/best.ckpt`、`last.ckpt` 和 `profile.json`。

## 3. 两个评测参照

```bash
python evaluate.py --config configs/dvm.yaml --experiment mean
python evaluate.py --config configs/dvm.yaml --experiment tip_direct
```

目的：`mean` 衡量不依赖样本上下文的填补能力（数值用训练集均值，类别用训练集众数）；`tip_direct` 衡量共同预训练模型的直接重建能力。两者均不进行后训练。

- `mean` 不读 checkpoint，统计量严格来自 train split。
- `tip_direct` 读 `experiments.pretrained_checkpoint`。
- 两者共用同一份固定评测 Mask，因此结果可直接对照。

## 4. 输出与阅读顺序

每次评测输出 `metrics.json`、`predictions.npz` 和 `config.yaml`。

按以下顺序读 `metrics.json`：

| 顺序 | 字段 | 含义 |
|---|---|---|
| 1 | `categorical_macro_over_fields` | 4 个类别字段 Accuracy/Macro-F1 的宏平均 |
| 2 | `numerical_macro_standardized` | 13 个数值字段标准化 MAE/RMSE 的宏平均 |
| 3 | `categorical` / `numerical` | 逐字段指标；数值同时给出原单位与标准化值 |
| 4 | `achieved_mask_rate` | 实际遮盖比例，用于确认 Mask 一致性 |

跨数值字段只汇总标准化误差，不混合不同物理量纲；类别与数值分别报告，不合成单一跨量纲指标。

`predictions.npz` 保存相同的 `sample_ids`、`targets`、`mask` 与预测，可用于逐样本分析。

## 5. 测试集与重复运行

验证集用于确认流程。切换到测试集时，在 YAML 设置 `evaluation.split: test`，同时把两个 `evaluation_output` 改为新的 test 目录，再执行同样的评测命令。TIP checkpoint 保持不变。

更换评测 Mask 种子属于另一项评测设定，需单独记录；保持 `evaluation.seed` 不变即可复用同一批评测单元。

## 6. 中断恢复

预训练中断后，在 YAML 的 `resume` 填写 `last.ckpt`，并把 `output` 改成新目录，执行 `python train.py --config configs/dvm.yaml`。保留相同模型、损失、优化器和训练上限配置；新目录记录续训过程，不会复制旧 best。

`resume` 与 `init_checkpoint` 只能设置一个：前者恢复完整训练状态，后者只加载权重并重建优化器。
