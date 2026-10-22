# 文档索引

本目录保存 TIP baseline 的工程说明，以及"一表多图（one table, many images）"研究设想的调研材料。
工程说明在 `main` 上已有；调研材料在分支 `research/one-table-multi-image` 上，`main` 不新增提交。

## 工程说明（既有）

| 文件 | 内容 |
|---|---|
| [TIP_differences.md](TIP_differences.md) | 与官方 TIP（commit `87c1908`）的计算逻辑对照、有意保留的差异、数据协议 `raw_complete_case_train_only_v3` |
| [CODE_GUIDE.md](CODE_GUIDE.md) | 代码结构与模块职责 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 训练与两个评测参照的执行顺序、`metrics.json` 阅读顺序 |

## 调研材料（本分支新增）

| 文件 | 内容 |
|---|---|
| [findings/pairing-evidence.md](findings/pairing-evidence.md) | 官方与本地代码的证据：数据侧是否"一表多图"、损失侧是否按行一对一 |
| [findings/images-per-record.md](findings/images-per-record.md) | 角度 D：每条表格记录对应几张图（DVM-CAR / UKBB 及 5 个候选数据集）、错误负样本占比量级、拿不到的数的尝试记录 |
| [lit/a_false_negatives.md](lit/a_false_negatives.md) | 角度 A：错误负样本与多正样本对比学习 |
| [lit/b_multiview_medical.md](lit/b_multiview_medical.md) | 角度 B：多实例/多视角医学影像与表格 |
| [lit/c_image_tabular.md](lit/c_image_tabular.md) | 角度 C：图像-表格预训练谱系（2023–2026，含 TIP 引用者与 STiL） |
| [idea-evaluation.md](idea-evaluation.md) | 五维评估与致命缺陷清单 |
| [research-report.md](research-report.md) | 综合调研报告：研究空白是否成立、最小可行实验设计 |
| [reading-list.md](reading-list.md) | 待精读文献清单（带链接与一句话理由） |
| [plan/roadmap.md](plan/roadmap.md) | 执行排期：P0–P6 阶段、3/6/12 月三张逐周表、五个中止门槛、风险登记 |
| [`tools/count_images_per_record.py`](../tools/count_images_per_record.py) | P0.1 只读统计脚本：每条记录图像数的分布与筛选后覆盖率，直接给 go / no-go |

## 一句话结论（2026-10-22 更正）

**官方预处理把多图压成了一图**：`Image_table` 有 1,451,784 张图、247,236 个唯一 `Adv_ID`（均值 5.87 图/广告），但 `drop_duplicates(subset=['Adv_ID'])` 无条件执行，最终只有 176,414 条一图一表样本（约 88% 图像未被使用），UKBB 侧同样是 `k=1`。所以"同记录多图互为负样本"在官方训练里不成立——最初那版结论（`*_all_views` 分支一广告多行）是误读 notebook 缩进，更正记录见 [findings/pairing-evidence.md](findings/pairing-evidence.md) 第 6 节。

真正成立的空白是：TIP 的 ITC 只能表达"一条记录 ↔ 一张图"（`labels = torch.arange(...)`，传进去的行标签从未被使用），因此它必须丢掉多出来的图；**"图像-表格预训练如何利用一条记录的多张图"从未被测试**，而 ViTa（平均池化 + 行级 InfoNCE）与 MaMA（多视角作正样本）已在医学侧分别走过两条路线。详见 [research-report.md](research-report.md)。
