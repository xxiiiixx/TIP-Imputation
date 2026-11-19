# 文档索引

一句话：在 TIP（ECCV 2024，图像-表格预训练）的基础上，研究**用训练集的图像库做检索来补全表格缺失值**。

现役分支 `research/retrieval-gallery`。多图实验在 `research/one-table-multi-image`，其数据、run 与评测已归档到服务器 `DVM/archive/`。

## 仓库内

| 文件 | 回答什么 |
|---|---|
| [CODE_GUIDE.md](CODE_GUIDE.md) | 代码结构与模块职责 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 预处理、训练、评测的命令顺序；论文口径与指标读法 |
| [TIP_differences.md](TIP_differences.md) | 与官方 TIP 的计算逻辑对照、数据协议 `dvm_tip_official`、有意保留的差异 |

## 服务器上（研究笔记）

`/backup01/caiwang/TIP/docs/`

| 文件 | 回答什么 |
|---|---|
| `plan.md` | 现役计划：检索式补全的设定、里程碑、中止点 |
| `problem.md` | 问题、数据长什么样、空白在哪 |

## 现在到哪了

- 数据：`dvm_tip` 已建成，清洗各阶段计数与 TIP 官方 notebook 逐项一致。
- 训练：TIP 复现（`runs/tip_repro`）已完成，第 276 轮早停，best 为第 226 轮（`val/mtr` 0.2129）。
- 评测：test 集 `mcar` σ=0.5，论文口径 **0.4655**（论文 0.4651，偏差 0.08%）；Mean 基线 1.0194。
- 检索库：`dvm_tip_train`（70,565 张，主索引，同车型 top-1 0.955）与 `dvm_tip_train_allviews`（420,139 张，消融；召回反而降到 0.884，视角主导）。
- 后处理检索：σ=0.3 / 0.5 / 0.7 上相对 TIP 分别 +1.2% / +1.6% / +4.3%；σ=0.7 时纯检索已追平 TIP。收益随缺失率上升，条件收益（按每行可见字段数）稳定在 5–11%。
- 端到端证据（M6，已暂停）：四种设计最好只到 test 0.4633，仍不及后处理 0.4581；训练集能压到 0.32 而验证集不动，说明拟合的是训练样本。
- 待做：后处理检索（M4）。
