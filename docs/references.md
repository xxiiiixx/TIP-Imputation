# 文献表

只列正文（[problem.md](<problem.md>)、[method.md](<method.md>)）真正引用到的条目。每条给出可解析的链接；标「未核」的不进正文主张。

## 0 精读建议（按优先级）

前四篇我读过全文，后三篇读过方法与实验节。**必读三篇决定我们的定位和损失形式，不读透就不要动笔。**

| 优先级 | 文献 | 读到什么程度、抓什么 |
|---|---|---|
| 必读 1 | [EchoTab 2610.13599](https://arxiv.org/abs/2610.13599) | §2：measurement token 如何 cross-attend 视图、重建损失预测什么；§5：把学到的注意力与心内科既有的「测量值—切面」对应关系对比——**这是我们缺的可解释性验证范式**，汽车广告没有专家表，得另想一个可核对的办法 |
| 必读 2 | [TGV 2503.14998](https://arxiv.org/abs/2503.14998) | §2：为什么**不要联合嵌入空间**、表格相似度怎么挑正对。界限不写清，审稿人会说「这就是 TGV 加个池化」 |
| 必读 3 | [2602.12727](https://arxiv.org/abs/2602.12727)（KDD'26） | Rand1LH / JointLH / LSEPair 的对比实验：JointLH 对正样本质量敏感、LSEPair 最稳。**直接定我们的损失形式和必做基线**，省一轮试错 |
| 次读 4 | [ViTa 2504.13037](https://arxiv.org/abs/2504.13037) | 只看池化消融表（mean / attention / max 差多少）。若它已证明 attention 不比 mean 好，M1 的预期要下调，M2 的增益才有意义 |
| 次读 5 | [Factorized Transport 2512.18117](https://arxiv.org/abs/2512.18117) | 主图/辅图如何加权、索引阶段如何离线融合——「一个记录一个向量」的直接对手方案 |
| 选读 6 | [CLEVER 2211.12054](https://arxiv.org/abs/2211.12054) | 结构最像我们（一袋图 + 无实例标签 + 对比注意力选实例），看它怎么防注意力塌到一两张图；它记录侧是知识图谱三元组，不是表格，这就是空间 |
| 选读 7 | [MCAT（ICCV'21）](https://doi.org/10.1109/iccv48922.2021.00398) | 条件化聚合的算子源头，看 co-attention 结构能否直接搬 |

## A 被改的基线

| 文献 | 出处 | 一句话 |
|---|---|---|
| TIP: Tabular-Image Pre-training | [arXiv:2407.07582](https://arxiv.org/abs/2407.07582)，ECCV 2024 | 行级 ITC + ITM + 表格重建；一条记录一张图 |

## B 聚合谱系

| 文献 | 出处 | 一句话 |
|---|---|---|
| Deep Sets | [arXiv:1703.06114](https://arxiv.org/abs/1703.06114) | 置换不变函数即 ρ(Σφ(x))，mean/sum/max 都是特例 |
| Attention-based MIL (ABMIL) | [arXiv:1802.04712](https://arxiv.org/abs/1802.04712) | 学习实例权重后加权求和 |
| TransMIL | [arXiv:2106.00908](https://arxiv.org/abs/2106.00908) | Transformer 做实例间交互再聚合 |
| ViTa | [arXiv:2504.13037](https://arxiv.org/abs/2504.13037)，MedIA 2025 | 9 个心脏切面**平均池化**后与表格做行级对比——聚合支在图-表预训练里的唯一代表 |

## C 条件化聚合（外部条件决定看哪些实例）

| 文献 | 出处 | 一句话 |
|---|---|---|
| MCAT | [DOI 10.1109/iccv48922.2021.00398](https://doi.org/10.1109/iccv48922.2021.00398)，ICCV 2021 | 基因组学特征作 query，对全切片 patch bag 做 co-attention；有监督 |
| HyperAdAgFormer | [arXiv:2601.21479](https://arxiv.org/abs/2601.21479) | 表格→超网络改写切片聚合权重；冠脉钙化 CT，病人级多切片，有监督 |
| EchoTab | [arXiv:2610.13599](https://arxiv.org/abs/2610.13599) | 测量值 token 对多视角超声 cross-attention，**表格重建**监督，明确不要负样本；注意力与心内科「测量值—切面」对应关系一致 |
| CLEVER | [arXiv:2211.12054](https://arxiv.org/abs/2211.12054) | 距离监督多示例：一袋图 + 实体对三元组，对比注意力选实例；无实例标签 |

## D 用表格改造配对或融合

| 文献 | 出处 | 一句话 |
|---|---|---|
| TGV | [arXiv:2503.14998](https://arxiv.org/abs/2503.14998) | UK Biobank 心脏 MR + 临床属性，用表格相似度构造跨病人正对，SimCLR 式，无联合嵌入空间 |
| Factorized Transport | [arXiv:2512.18117](https://arxiv.org/abs/2512.18117)，WSDM'26 | Etsy 100 万 listing，每 listing 约 10 图 + 6 文本视图，factorized OT 加权融合，权重来自主图/辅图元数据 |
| BiListing | [arXiv:2508.20396](https://arxiv.org/abs/2508.20396)，CIKM'25 | Airbnb 多图 listing + 结构化字段融成单一表示；不训对比模型 |
| MMCL | [arXiv:2303.14080](https://arxiv.org/abs/2303.14080) | 医学图-表对比，一条记录一张图 |

## E bag 级对比与多正样本

| 文献 | 出处 | 一句话 |
|---|---|---|
| MIL-NCE | [arXiv:1912.06430](https://arxiv.org/abs/1912.06430) | 视频多片段对文本做多示例 NCE；结构最同型 |
| SupCon | [arXiv:2004.11362](https://arxiv.org/abs/2004.11362) | 同类多正样本对比损失 |
| FNC | [arXiv:2011.11765](https://arxiv.org/abs/2011.11765) | 假负样本的成因与危害 |
| IFND | [arXiv:2106.03719](https://arxiv.org/abs/2106.03719) | 语义类越多，假负伤害越大 |
| Multi-positive passages | [arXiv:2602.12727](https://arxiv.org/abs/2602.12727)，KDD'26 | 系统比较多正样本聚合；Rand1LH 基线，LSEPair 最稳，JointLH 对正样本质量敏感 |

## F 位置偏置与噪声对应

| 文献 | 出处 | 一句话 |
|---|---|---|
| Logit-Attention Divergence | [arXiv:2605.11591](https://arxiv.org/abs/2605.11591) | 多图模型的预测被输入顺序主导 → 置换不变性是硬要求 |

## G 解耦

| 文献 | 出处 | 一句话 |
|---|---|---|
| DVCCA | [arXiv:1610.03454](https://arxiv.org/abs/1610.03454) | 双视图共享/私有分解（视图级） |
| DFPL | [arXiv:2606.05455](https://arxiv.org/abs/2606.05455) | 共享/模态特有原型做图-表缺失模态分类；原型级、有监督 |

## H 数据集

| 文献 | 出处 | 一句话 |
|---|---|---|
| DVM-CAR | [DOI 10.1145/3534678.3539149](https://doi.org/10.1145/3534678.3539149)，KDD 2022（AGPIS） | 汽车广告数据集与其主图选择任务；TIP 用的就是它的 176,414 对 |
| M5Product | [DOI 10.1109/CVPR52688.2022.02057](https://doi.org/10.1109/CVPR52688.2022.02057)，CVPR 2022 | 电商多模态预训练；SCALE 权重是模态级 |
| MIVC | [arXiv:2312.17109](https://arxiv.org/abs/2312.17109)，WACV'24 | 电商多图商品的置换不变聚合 |

## 未核验，勿引用

- CaMIL（AAAI'24，讨论实例注意力被伪相关实例劫持）——只见二手转述，未取到原文。
- CLAM（病理多示例注意力）——未取到可解析链接。
- EchoPrime（用超声报告做对比）——只见 EchoTab 正文转述，未取原文。

## 核验方式

全部经 `https://arxiv.org/abs/<id>` 或 `https://doi.org/<doi>` 解析出对应标题；正文引用到的关键论断另读过全文（EchoTab、TGV、Factorized Transport、CLEVER 四篇逐节读过，不是只看摘要）。取全文的脚本不随仓库分发，在项目外 `../_toolbox/fetch_paper.py`。
