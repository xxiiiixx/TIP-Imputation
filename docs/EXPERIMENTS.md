# 跑法：预处理 → 训练 → 评测

数字不进这份文件，进 [results.md](<results.md>)：四行主表、字段级降幅、待跑清单都在那里。

## 1. 固定共同输入

在 `configs/dvm.yaml` 中设置 `data.root`（预处理产物）、`data.image_root`（原始图，配置 `data.image_format: jpg` 时直接读 300×300 的 jpg，不再落 npy）。两个评测参照共用 metadata、数据划分、图像、评测 Mask 和解码方式。

当前协议：验证集、MCAR 0.5、seed 2024、正常图像、全局类别解码。训练种子由顶层 `seed` 控制，评测种子由 `evaluation.seed` 控制，二者独立。

每次运行都创建新的目录，已有目录（包括空目录）会报错。

终端可覆盖的只有这几项，其余一律读 YAML：训练 `--max-epochs` / `--warmup-epochs` / `--limit-train-batches` / `--batch-size` / `--sample` / `--aggregate` / `--seed` / `--output`；评测 `--split` / `--mask-rate` / `--mechanism` / `--sample` / `--checkpoint` / `--output`。

## 2. 准备 TIP 权重

若已有共同 TIP checkpoint，可跳过本节。否则依次执行：

```bash
python prepare.py --config configs/dvm.yaml
python train.py --config configs/dvm.yaml
```

`prepare.py` 生成表格、观测 Mask、manifest 与 metadata，每条记录保留首图 + 随机补到 `prepare.k_max` 张（默认 4）。`train.py` 按 `loss.weights` 训练 ITC/ITM/MTR，最多 500 轮，按 `val/mtr` 早停并保存 best。

一条记录一个样本：袋里装几张由 `data.sample` 决定（`all` 全装、`first` 只装首图、`random` 每步随机一张）。`first` 与单图基线是同一份配置的同一个记录集，可直接对照。

输出目录由顶层 `output` 指定，产物为 `config.yaml`、`metadata.json`、`metrics/metrics.csv`、`checkpoints/best.ckpt`、`last.ckpt` 和 `profile.json`。

## 3. 两个评测参照

```bash
# 数据根；下面的路径都相对它
R=/backup01/caiwang/TIP/DVM

# 常数基线：数值用训练集均值、类别用训练集众数，不读 checkpoint
python evaluate.py --config configs/dvm.yaml --experiment mean

# 模型直接重建（我们的默认口径：50% MCAR，遮全部 17 个字段）
python evaluate.py --config configs/dvm.yaml --experiment tip_direct \
    --checkpoint $R/runs/bag_mean/checkpoints/best.ckpt --split val \
    --output $R/results/val/<实验名>

# 论文 Table 2 的口径：类别字段整列遮、连续字段按 σ 遮、只评连续字段
python evaluate.py --config configs/dvm.yaml --experiment tip_direct \
    --checkpoint $R/runs/bag_mean/checkpoints/best.ckpt --split test \
    --mechanism paper --mask-rate 0.5 --output $R/results/test/<实验名>
```

`mean` 不读 checkpoint，统计量严格来自 train split 且按记录去重；`tip_direct` 读 checkpoint（`--checkpoint` 优先于 YAML 的 `experiments.pretrained_checkpoint`）。两者共用同一份固定评测 Mask，因此结果可直接对照。

只有 `--mechanism paper` 的数才能和论文的 0.3899 / 0.4651 / 0.5055 同栏比；默认 `mcar` 遮全部 17 个字段，比它低是正常的。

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
