# 跑法：预处理 → 训练 → 评测

现役协议是 **`dvm_tip`**：对齐 TIP 论文（ECCV 2024）的一图一表划分。跑出来的数字记到服务器 `docs/plan.md`。

## 1. 固定共同输入

配置 `configs/tip_repro.yaml`（继承 `base.yaml`）：

| 键 | 值 |
|---|---|
| `data.root` | `/backup01/caiwang/TIP/DVM/data/dvm_tip` |
| `data.image_root` | `/backup01/caiwang/TIP/DVM/data/resized_DVM`（`data.image_format: jpg` 时直读 jpg） |
| `data.sample` | `first`（一条记录只有一张图） |
| `model.aggregate` | `mean` |
| `loss.image_aux_weight` | `0.0`（单图，图像级辅助 ITC 无意义） |

训练种子由顶层 `seed` 控制，评测种子由 `evaluation.seed` 控制，二者独立。每次运行都创建新目录，已存在的目录会报错。

终端可覆盖：训练 `--max-epochs` / `--warmup-epochs` / `--limit-train-batches` / `--batch-size` / `--sample` / `--aggregate` / `--seed` / `--output`；评测 `--split` / `--mask-rate` / `--mechanism` / `--sample` / `--checkpoint` / `--output`。

## 2. 数据与训练

```bash
R=/backup01/caiwang/TIP/DVM
python prepare_tip.py --raw-root $R/data --output $R/data/dvm_tip   # 一次性；已有目录会报错
python train.py --config configs/tip_repro.yaml
```

`prepare_tip.py` 复刻官方 notebook 的清洗链（先挂图像再全表 dropna、一图一记录取 `Image_table` 首行、物理尺寸同车型填补并 ±50 抖动、40/10/50 分层），目标计数 train 70,565 / val 17,642 / test 88,207、286 车型。三处有意偏离写在产物 `metadata.json` 的 notes 里。

`train.py` 按 `loss.weights = [1, 1, 1]` 训练 ITC/ITM/MTR（各占 1/3，ITC 内部双向各 0.5），最多 500 轮，按 `val/mtr` 早停并保存 best。

## 3. 评测

```bash
R=/backup01/caiwang/TIP/DVM

# 常数基线：数值用训练集均值、类别用训练集众数，不读 checkpoint
python evaluate.py --config configs/tip_repro.yaml --experiment mean \
    --split test --mechanism mcar --mask-rate 0.5 --output $R/results/<实验名>

# 模型直接重建
python evaluate.py --config configs/tip_repro.yaml --experiment tip_direct \
    --checkpoint $R/runs/tip_repro/checkpoints/best.ckpt --split test \
    --mechanism mcar --mask-rate 0.5 --output $R/results/<实验名>
```

**与论文同栏比用 `--mechanism mcar`**：它按 cell 无放回抽样，等价于官方的 RVM；σ ∈ {0.3, 0.5, 0.7} 分别跑。

`--mechanism paper`（类别整列遮、连续按 σ 遮）是本项目自定义的口径，只有归档里的历史结果用过，**不要再用它对齐论文**。

## 4. 读指标

评测输出 `metrics.json`、`predictions.npz`、`config.yaml`。`metrics.json` 里：

| 字段 | 含义 |
|---|---|
| `numerical_paper_standardized` | **论文口径**：13 个字段各自在被遮单元上算 MSE，取平均后开方（`sqrt(mean(MSE))`） |
| `numerical_macro_standardized` | 13 个连续字段各自的标准化 RMSE 再取平均（`mean(sqrt(MSE))`） |
| `numerical_micro_pooled` | 所有被遮连续单元合并后的 RMSE（`sqrt(总SSE/总N)`） |
| `categorical_macro_over_fields` | 4 个类别字段 Acc / Macro-F1 的宏平均 |
| `achieved_mask_rate` | 实际遮盖比例，用于确认 Mask 一致 |

对外**只报 `numerical_paper_standardized`**：它就是 TIP 论文表里的数，可以直接比。`numerical_macro_standardized` 因为开方是凹函数，恒小于论文口径，不能拿去和 0.4651 比。`numerical_micro_pooled` 是官方训练损失的汇总方式，字段单元数不平衡时与论文口径有出入，作为参考。

`predictions.npz` 保存 `sample_ids`、`targets`、`mask` 与预测，任何口径都能从它重算。

## 5. 测试集与重复运行

验证集用于确认流程，测试集用于报告。切换 split 时在命令里传 `--split test`，输出目录必须是新路径。更换评测 Mask 种子属于另一项评测设定，需单独记录。

## 6. 检索库（gallery）

```bash
R=/backup01/caiwang/TIP/DVM
python build_gallery.py --config configs/tip_repro.yaml \
    --checkpoint $R/runs/tip_repro/checkpoints/best.ckpt --split train \
    --batch-size 256 --num-workers 4 --output $R/gallery/dvm_tip_train
```

`--per-record first`（默认）每记录只编码一张，就是 `dvm_tip` 协议指定的那张，和训练/评测
输入同源；`--per-record all` 按官方 `Image_table` 取该广告的全部视角（train 平均 5.95 张）。

两种表示同一次前向一起产出：`feat_visual.npy`（ResNet 池化，2048 维）与 `feat_itc.npy`
（对比投影，维度随 `model.projection_dim`）。两者都存 fp16，外加 `sample_ids.npy` /
`adv_ids.npy` / `genmodel.npy` 三个逐图对齐的标识和 `metadata.json`。产物不预归一化，
检索端自己 L2 归一化。图像走评测预处理（只 resize），同一张图每次编码结果一致。

`sample_ids.npy` 的语义随模式变：`first` 模式是记录的 `sample_id`，`all` 模式是官方
`Image_name`。输出目录必须不存在；`--limit N` 只编码前 N 条（记录数或图像数），用于冒烟测试。

现役两个库：`dvm_tip_train/`（70,565 张，主索引）与 `dvm_tip_train_allviews/`（420,139 张，
消融用）。全视角库把同车型召回从 0.955 拉低到 0.884，因为视觉相似度被拍摄视角主导
（top-1 邻居 71% 同 `Predicted_viewpoint`）——详见服务器 `docs/plan.md`。

## 7. 检索式补全（后处理）

```bash
R=/backup01/caiwang/TIP/DVM
python retrieve_impute.py --config configs/tip_repro.yaml \
    --checkpoint $R/runs/tip_repro/checkpoints/best.ckpt \
    --gallery $R/gallery/dvm_tip_train --split test \
    --recall 200 --ks 1 3 5 10 20 50 --output $R/results/retr_itc_mcar50
```

用 test 记录的图做 query，在 train 库里召回 top-`recall`，同一广告只留最高分那张，
再**只在可见字段**（有真值且本次没被评测掩码遮住）上算距离重排，取前 k 反距离加权融合。
`--signal visual` 换成长度 2048 的池化特征；默认 `itc`（128 维对比投影）。
`--metric corr` 让每个目标字段各有一个距离，证据字段按与它的相关性加权；默认 `uniform` 共用距离。
`--mask-rate` / `--mechanism` 覆盖评测掩码，必须与同组的 `evaluate.py` 一致。

输出目录含 `metrics.json`（按 k 汇总）和逐 k 的 `predictions_k*.npz`，
与 `evaluate.py` 的产物同样可以重算任何口径。

半监督设定：融合权重若需要调，**在 val 上拟合、在 test 上报告**；直接拿 test 调参的数字不能进表。

## 8. 中断恢复

预训练中断后，在 YAML 的 `resume` 填 `last.ckpt`、把 `output` 改成新目录，再执行 `python train.py --config configs/tip_repro.yaml`。`resume` 与 `init_checkpoint` 只能设一个：前者恢复完整训练状态，后者只加载权重并重建优化器。
