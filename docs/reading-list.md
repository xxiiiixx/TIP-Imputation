# 待精读清单

按"对当前方案的决定性"排序。带 ✅ 的是已读到全文的（其余只核过题录与摘要）。所有条目都出现在 [lit/](lit/) 的四份角度文件里，题录已用 arXiv API 核过。

## P0：决定方案能不能立住

| # | 文献 | 为什么必须读 |
|---|---|---|
| 1 | ✅ **Towards Cardiac MRI Foundation Models: Comprehensive Visual-Tabular Representations (ViTa)** — Zhang et al., MedIA 2025 · [arXiv:2504.13037](https://arxiv.org/abs/2504.13037) · [代码](https://github.com/Yundi-Zhang/ViTa) | **设定重合度最高**：42,000 名 UKB 受试者、每名 9 个切片（6 短轴 + 3 长轴、每片 50 帧）+ 117 项表格特征。它把切片**平均池化**后再算行级对称 InfoNCE——即"用聚合消灭多图问题"。是本文最强的"先聚合再一对一"基线，也是审稿人第一个会拿来比的工作。 |
| 2 | ✅ **MaMA** — IPMI 2025 · [arXiv:2409.18119](https://arxiv.org/abs/2409.18119) · [代码](https://github.com/XYPB/MaMA) | **唯一把"同记录的多张图"放进对比目标并有收益的证据**：同 study 内另一视角图采样为正样本，EMBED 上 BI-RADS bACC 39.75 / AUC 77.50 vs MM-MIL 35.11 / 76.12。但它只做"每步多采一张"，不是 bag 级多正样本——正是可以推进的位置。 |
| 3 | **TIP: Tabular-Image Pre-training for Multimodal Classification with Incomplete Data** — ECCV 2024 · [arXiv:2407.07582](https://arxiv.org/abs/2407.07582) | 本体。要注意它正文只说 "176,414 image-tabular pairs"，全篇没有视角筛选/多图使用的讨论（`viewpoint`/`front` 检索无命中）。 |
| 4 | **Supervised Contrastive Learning (SupCon)** — Khosla et al., NeurIPS 2020 · [arXiv:2004.11362](https://arxiv.org/abs/2004.11362) | 多正样本 `L_out` 的标准形式，本文损失可直接采用；也是"同组所有正样本同时入账"的规范写法。 |
| 5 | **MIL-NCE（End-to-End Learning ... from Uncurated Instructional Videos）** — Miech et al., CVPR 2020 · [arXiv:1912.06430](https://arxiv.org/abs/1912.06430) | 结构上最同型：一段文本 ↔ 多个视频片段，取 max over positives。把它对调成"一行表格 ↔ 多张视图"几乎逐项对应，可直接借用其损失与"正样本不足时怎么退化"的讨论。 |

## P1：决定"提升从哪来"

| # | 文献 | 为什么读 |
|---|---|---|
| 6 | **Boosting Contrastive SSL with False Negative Cancellation (FNC)** — Huynh et al., 2020 · [arXiv:2011.11765](https://arxiv.org/abs/2011.11765) | 假负样本伤害的量化：1% 标签微调下 ImageNet top-1 +5.8%。是"这件事值得做"的引文来源。 |
| 7 | **Incremental False Negative Detection (IFND)** — Chen et al., ICLR 2022 · [arXiv:2106.03719](https://arxiv.org/abs/2106.03719) | 给出条件性结论："语义概念越多，假负样本负面影响越大"。DVM 有 283/286 个车型类，属高风险情形——可用来支撑数据集选择。 |
| 8 | **NNCLR** — Dwibedi et al., ICCV 2021 · [arXiv:2104.14548](https://arxiv.org/abs/2104.14548) | "补正样本"路线的代表（用近邻当正样本），ImageNet 线性评估 71.7→75.6。它是"没有真实分组时也能造正样本"的对照，审稿人会问"为什么不直接用 NNCLR"。 |
| 9 | **Debiased Contrastive Learning** — Chuang et al., NeurIPS 2020 · [arXiv:2007.00224](https://arxiv.org/abs/2007.00224) | "改分母"路线：不需要分组标签，靠估计负样本分布去偏。是本文方法的一个可比较替代（无需 `Adv_ID` 也能缓解）。 |
| 10 | **MAFA: Managing False Negatives for VL Pre-training** — Byun et al., CVPR 2024 · [arXiv:2312.06112](https://arxiv.org/abs/2312.06112) | 最接近的工程配方：挖出假负样本转正 + label smoothing。它的分组来自文本相似度挖掘，没有表格模态——用来界定"我们多了什么"。 |
| 11 | **GloFND** — Balmaseda et al., ICML 2025 · [arXiv:2502.20612](https://arxiv.org/abs/2502.20612) | 把假负样本检测扩到全数据集（on the fly），正好对应"同组样本可能落在 batch 外"这一现实约束。 |
| 12 | **Training Dense Retrievers with Multiple Positive Passages** — Wang et al., KDD 2026 · [arXiv:2602.12727](https://arxiv.org/abs/2602.12727) | **本文最大的方法论警示**：系统比较 JointLH / SumMargLH / LSEPair 后发现"随机只采一个正样本（Rand1LH）"是很强的基线。若不做 Rand1LH 对照，多正样本的收益可能只是"采到的那张恰好不同"。 |
| 13 | **HyperAdAgFormer** — ISBI 2026 · [arXiv:2601.21479](https://arxiv.org/abs/2601.21479) · [代码](https://github.com/Shiku-Kaito/HyperAdAgFormer) | 病人级多切片 MIL（冠脉钙化 CT），用**超网络按表格生成图像聚合参数**——「表格决定看哪张切片」最干净的实现，动机原文就是医生按表格调整看切片的重点。但**有监督、非对比、非预训练**，数据也不是广告。是最接近的算子先例，related work 必须处理。 |

## P2：背景与数据

| # | 文献 | 为什么读 |
|---|---|---|
| 14 | **Unlocking the diagnostic potential of ECGs through information transfer from cardiac MRI (MMCL)** — Turgut et al., 2023 · [arXiv:2303.14080](https://arxiv.org/abs/2303.14080) | TIP 的 UKBB 子集上游（"40,000 UK Biobank subjects"），要引用 UKBB 侧数字时的口径来源。 |
| 15 | **MEDFORM** — 2025 · [arXiv:2501.13277](https://arxiv.org/abs/2501.13277) · [代码](https://github.com/DigitalHealthcareLab/25MultiModalFoundationModel) | CT 多切片：MIL 聚合切片后做跨模态对比。与 ViTa 一起构成"聚合路线"的两个独立证据。 |
| 16 | **M5Product** — Dong et al., 2021 · [arXiv:2109.04275](https://arxiv.org/abs/2109.04275) | 表格+图像对比预训练的天花板（商品级一对一）。用来界定"表格当模态"不是本文首创。 |

## P1b：同期工作（必须正面处理或正面打败）

| # | 文献 | 为什么读 |
|---|---|---|
| 17 | **STiL: Semi-supervised Tabular-Image Learning** — Du et al., CVPR 2025 · [arXiv:2503.06277](https://arxiv.org/abs/2503.06277) | TIP 同组后续，走"有限标注 + 大量无标注"的半监督路线。要确认它是否也碰了样本粒度（核查结论：没有，仍是 1 表 ↔ 1 图）。 |
| 18 | ✅ **TGV** — Hasny et al., WACV 2026 · [arXiv:2503.14998](https://arxiv.org/abs/2503.14998) | **最该防守的一篇**：正面论证了表-图里的假负样本，但解法是"跨受试者按表格相似度重配对"（原文："Instead of relying on different views of the same image for training, TGV defines pairs between different subjects in the batch based on their tabular similarity"）。与本文"补正样本"是两条不同路线，必须正面比较。 |
| 19 | **Cross-Tabular Barriers** — Fu et al., AAAI 2026 · [arXiv:2512.14026](https://arxiv.org/abs/2512.14026) | 做"一表多队列"跨表迁移，配对定义仍是同一样本 1:1。引它来说明"表格侧的问题被研究过，但粒度没变"。 |
| 20 | **No Data? No Problem** — Hasny et al., 2025 · [arXiv:2512.19602](https://arxiv.org/abs/2512.19602) | 同用 DVM 的 70,565 对，研究表格缺失值鲁棒性。是"同一数据上的邻域工作"，可用来对齐数字口径。 |

| 21 | **Encoder Choice（表格编码器对图-表预训练的影响）** · [arXiv:2607.07756](https://arxiv.org/abs/2607.07756) | 提醒：换表格编码器（尤其 TabPFN 类）可能吃掉大部分增益。实验里编码器必须固定，否则提升无法归因。 |

## 读的顺序建议

先 1、2、3（弄清"别人怎么处理一表多图"），再 4、5、12（把损失形式和"随机单正样本"这个坑定下来），其余按需。第 12 篇如果结论偏负面（Rand1LH 已足够），方案的价值就要重写成"bag 级对齐在表格模态上的适用边界"而不是"性能提升"。
