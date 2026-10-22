# 角度 C：电商/产品「一商品多图 + 属性表」的多模态预训练

> 检索与核验方式：所有条目均以 `arxiv.org/abs/<id>` 摘要页原文或 OpenAlex / Crossref 的 DOI 记录逐条核对（标题、年份、会议）。本次 arXiv API（`export.arxiv.org/api/query`）全程不可用（持续返回 `unsupported content type "unknown"`），Semantic Scholar API 持续 429，故核验走 `arxiv.org` 的 abs 页与搜索页 + OpenAlex 批量 DOI 查询。核不上的条目一律不写入主表，集中列在第五节。

---

## ① 结论摘要

1. **「多图商品 + 属性表」的 bag 级对比预训练，在本次检索范围内没有找到。** 最接近的是 Factorized Transport Alignment（arXiv:2512.18117，WSDM'26）：它显式区分主图与辅图、训练期对辅图随机采样加权、推理期把多视图融合成单一缓存向量——但它的「多视图」是多张图 + 辅助文本视图，**不含结构化属性表**，且对齐用的是最优传输近似而非 InfoNCE 式对比。
2. 电商侧的图像聚合只有三条成熟路线：**(a) 只留一张**（AGPIS 的主图选择 + 去重；TIP 自身只保留 17.6% 的图像）；**(b) 置换不变网络压成一个向量**（MIVC，但只用于下游 VQA/分类/描述，不做对比预训练）；**(c) 训练期采样加权 + 推理期融合**（Factorized Transport）。
3. **用属性做条件去加权「不同图」这件事，基本没人做。** 属性引导注意力（AG-MAN、车辆 re-ID 的 view-aware / multi-query 系列）都是「在单张图内部按属性定位区域或层级」；M5Product 的 SCALE 自适应融合权重是**模态级**（图/文/表/视频/音频），也不是图级。跨图的条件化加权只在医学多图 + 表格里出现过（见角度 B 的 HyperAdAgFormer），电商侧是空的。
4. **「主图与细节图信息量不同」被显式建模过，但都在检索/排序工程里，不在预训练里**：AGPIS 把主图选择当独立模块，arXiv:1811.07996 把一商品的多图当成一个集合去优化「数量 + 质量 + 顺序」。唯一把主/辅图差异写进对齐目标的是 Factorized Transport（2026）。
5. 表格-图像预训练谱系（TIP、MMCL、CITab、RoVTL）在摘要层面**一致地把一条记录当单图 + 表格**，处理的是表格缺失、列头语义、假负样本，没有一篇处理多图。这正好是我们 bag 化的空位，但也意味着**没有现成的 bag 级表格条件化对比目标可抄**。
6. 多图检索侧有一个新警示：多图输入存在**位置偏置**（arXiv:2605.11591），预测被输入顺序主导而非语义相关性。bag 设计必须交代「顺序」这件事——要么置换不变，要么显式编码主图位置。

---

## ② 文献表

| 标题 | 会议/年份 | arXiv/DOI | 场景/数据 | 多图怎么处理 | 属性是否参与 | 预训练还是下游 | 与我们的关系 |
|---|---|---|---|---|---|---|---|
| TIP: Tabular-Image Pre-training for Multimodal Classification with Incomplete Data | ECCV 2024 | arXiv:2407.07582 · DOI 10.1007/978-3-031-72633-0_27 | DVM-CAR 二手车广告（17 字段表 + 平均 5.87 图/条） | 去重后每广告只留 1 张图（176,414 条，仅用 17.6% 图像） | 表格是对齐的另一端，另有跨模态交互模块 | 预训练（ITC + ITM + 表格掩码重建） | 我们的基线；bag 化就是改它的样本粒度 |
| M5Product: Self-harmonized Contrastive Learning for E-commercial Multi-modal Pretraining | CVPR 2022 | arXiv:2109.04275 · DOI 10.1109/CVPR52688.2022.02057 | 5 模态电商（图/文/表/视频/音频），6000+ 类、5000+ 属性 | 商品级 1:1；多图只作为数据存在，不聚合 | 表格是 5 个模态之一；SCALE 的「重要性」由模态嵌入学出，是**模态级**权重 | 预训练 | 最相关的电商多模态数据集与基线；说明「模态级加权」已被占，图级没有 |
| Product1M: Towards Weakly Supervised Instance-Level Product Retrieval via Cross-modal Pretraining | ICCV 2021 | arXiv:2107.14572 · DOI 10.1109/ICCV48922.2021.01157 | 100 万+ 图-文对，含单商品图与多商品图 | 这里的「多」= **一张图里多个商品实例**，不是一商品多图 | 无结构化属性表（用标题/描述） | 预训练（CAPTURE） | 提醒：instance-level 检索 ≠ bag，两者常被混淆 |
| DVM-CAR: A large-scale automotive dataset for visual marketing research and applications | IEEE BigData 2022 | arXiv:2109.00881 · DOI 10.1109/BigData55660.2022.10020634 | 1.4M 图 / 899 车型 / 英国二手车广告十余年 | 每广告 5.87 图（最多 99），但后续工作普遍只用 1 张 | 有 model specification 与销售信息表 | 数据集 | 我们的数据源；多图从未被系统性用起来 |
| ECLIP: Learning Instance-Level Representation for Large-Scale Multi-Modal Pretraining in E-commerce | CVPR 2023 | arXiv:2304.02853 | 1 亿级电商数据 | 用一组**可学习 instance query** 在解码器里聚合「图内商品实例」 | 否（用标题/文本） | 预训练 | 「查询式聚合」可借；但聚合对象是图内实例，不是同一商品的多图 |
| MIVC: Multiple Instance Visual Component for Visual-Language Models | WACV 2024 | arXiv:2312.17109 | 公开电商数据集，**每商品多张图** | **置换不变的神经网络把变长图集压成一个表示**，插在现成 VLM 前面；并分析**每张图对下游任务的贡献** | 否（图 + 文本，无属性表） | 下游（VQA / 分类 / captioning） | 最接近「bag 聚合 + 图重要性」的电商工作；缺的是对比预训练与属性条件 |
| Factorized Transport Alignment for Multimodal and Multiview E-commerce Representation Learning | WSDM 2026 | arXiv:2512.18117 | 1M listings + 0.3M interactions（Etsy/Poshmark 类开放市场） | 指出 VLM 只对齐标题与**主图**、忽略非主图与辅助文本视图；训练期强调主视图、**对辅视图随机采样**，成本从 O(视图²) 降到每条常数；推理期**所有视图融合成单一缓存嵌入** | 否（辅助**文本**视图，摘要未提属性表） | 对齐预训练（最优传输的轻量近似，非 InfoNCE） | **与我们的 bag 设计最同构**；差别：无表格、非对比、面向检索而非分类 |
| Automatic Generation of Product-Image Sequence in E-commerce (AGPIS) | KDD 2022 | arXiv:2206.12994 · DOI 10.1145/3534678.3539149 | 京东，约 150 万商品的图序列 | **主图选择 + 去重 + 不合规内容检测**（MUIsC 多模态统一图序列分类器） | 商品文本描述作辅助语义；评审反馈作额外训练目标 | 下游（工业有监督多任务系统） | TIP「去重成 1 张」的上游工程来源；也是「主图选择是独立问题」的证据 |
| A Smart System for Selection of Optimal Product Images in E-Commerce | IEEE BigData 2018（Industry & Government Track） | arXiv:1811.07996 · DOI 10.1109/BigData.2018.8622259 | 超大电商目录 | 把一商品的多图当**一个集合**：聚合各供应商图，输出「最优数量 + 最优质量 + 最优顺序」 | 否 | 下游（内容管理 / 排序系统） | 「图集合」视角的最早工程化表述；不学生成商品表征 |
| Fashion-IQ: A New Dataset towards Retrieval from Relative Captions | CVPR 2019 | arXiv:1905.12794 | 时尚检索，人类写的相对描述 | 单图查询 vs 单图目标 | 是：派生视觉属性标签 + 真实商品描述 | 下游（检索基准） | 「属性标签 + 相对描述」的标注范式，可作 bag 内图文对的监督来源 |
| Attribute-Guided Multi-Level Attention Network for Fine-Grained Fashion Retrieval (AG-MAN) | IEEE Access 2024 | arXiv:2301.13014 · DOI 10.1109/ACCESS.2024.3383785 | FashionAI / DeepFashion / Zappos50k | 单图；多级特征增强 | **是：改进的属性引导注意力模块**，但作用在**图内的层级/区域**上 | 下游（细粒度检索） | 属性引导注意力的典型形态；证明该机制成熟，但从不跨图 |
| View-aware attribute-guided network for vehicle re-identification | Multimedia Systems 2023 | DOI 10.1007/s00530-023-01077-y | 车辆 re-ID（多视角） | 多视角图像按视角组织 | 是（属性引导） | 下游 | 车辆域「多视角 + 属性」最接近的先例 |
| Multi-View Fusion based Attribute Network for Multi-Query Vehicle Re-identification | ICSP 2023 | DOI 10.1109/ICSP58490.2023.10248914 | 车辆 re-ID，多张查询图 | 多查询图融合成一个表征 | 是（属性网络） | 下游 | 「多张图 → 一个表征」在车辆域的做法 |
| No Data? No Problem: Robust Vision-Tabular Learning with Missing Values (RoVTL) | arXiv 2025-12（v2 2026-05） | arXiv:2512.19602 | UK Biobank 心脏 MRI + 表格；并扩展到 **car advertisements 数据集** | 单次扫描/单图，**摘要未涉及多图** | 是：表格缺失率作数据增广 + Tabular More vs Fewer loss + gated cross-attention 融合 | 预训练 + 下游微调 | 表格侧鲁棒性的最新基线；说明「表格缺失」已被做透，多图仍是空白 |
| Cross-Tabular Barriers in Multimodal Contrastive Learning (CITab) | AAAI 2026 | arXiv:2512.14026 | AD 诊断 3 队列 4461 人 | 单图 1:1 | 是：列头作文本语义线索 + P-MoLin | 预训练 | 表格侧壁垒分析；同样不处理多图 |
| Best of Both Worlds: Multimodal Contrastive Learning with Tabular and Imaging Data (MMCL) | CVPR 2023 | arXiv:2303.14080 · DOI 10.1109/CVPR52729.2023.02291 | UK Biobank 4 万人 + 120 临床特征；另在 **DVM-CAR** 验证 | 单图 1:1 | 是：label-as-a-feature（LaaF） | 预训练（SimCLR + SCARF） | TIP 的前身；DVM-CAR 上最早的图-表对比 |
| Robust Visual Representation Learning with Multi-modal Prior Knowledge for Image Classification Under Distribution Shift (KGV) | arXiv 2024 | arXiv:2410.15981 | 含 DVM-CAR 的分布偏移分类 | 摘要未涉及多图聚合 | 是（多模态先验知识图谱 + 合成图） | 预训练 + 分类 | DVM-CAR 后续工作之一；说明该数据集仍活跃 |
| Logit-Attention Divergence: Mitigating Position Bias in Multi-Image Retrieval via Attention-Guided Calibration | arXiv 2026 | arXiv:2605.11591 | MS-COCO 系多图检索基准 | **多图输入存在位置偏置**：输出 logit 被输入顺序主导，而内部注意力其实对齐了相关视觉证据；提出免训练、注意力引导的实例级校准 | 否 | 下游（推理期去偏） | 直接警示：bag 内顺序不是中性的；要么置换不变，要么显式建模主图位置 |

---

## ③ 主题小节

### 3.1 电商多图商品：数据集很丰富，用法很单一

M5Product（CVPR 2022）是这一支最标准的参照：五种模态、6000+ 类、5000+ 属性，一条商品记录天然包含多张图、一段文本、一张属性表、视频与音频。它的对比学习是**商品级 1:1**，多图在数据里存在但不进入目标函数；SCALE 的「自适应融合」学到的是**模态之间**的重要性，不是同一模态内部各张图之间的重要性。Product1M 常被误当成「多图商品」的先例，实际它的「多」指**一张图里有多个商品实例**（弱监督实例级检索），与我们的 bag 不是一回事——这一点在写作时需要明确区分，否则容易被审稿人认为我们在重复 Product1M。

DVM-CAR 的情况恰好相反：数据里平均 5.87 张图、最多 99 张，但后续工作（MMCL、KGV、RoVTL 的车辆扩展）几乎都按单图用。**多图在 DVM-CAR 上从来没有被系统性使用过**，这是我们的立足点。

### 3.2 图像聚合的三条路线

| 路线 | 代表 | 聚合发生在 | 是否学「哪张图更重要」 | 是否用于对比预训练 |
|---|---|---|---|---|
| 只留一张（选择 / 去重） | AGPIS（KDD 2022）、TIP（ECCV 2024） | 数据预处理阶段 | 否（规则或分类器选主图） | 是（但 bag 已被压成单图） |
| 置换不变网络压成向量 | MIVC（WACV 2024） | 下游任务头之前 | 部分（报告每图贡献度） | **否**（插在 VLM 上做 VQA/分类/描述） |
| 训练期采样加权 + 推理期融合 | Factorized Transport（WSDM'26） | 训练与推理分开处理 | **是**（强调主视图、随机采样辅视图） | 是（OT 式对齐，非 InfoNCE） |

第三条是唯一同时满足「训练期区分主辅」「推理期保持两塔效率」的做法，而且它明确点出了问题的本质：**视图数增加会让训练成本按平方增长**。它的解法——训练时随机采样辅视图、推理时把全部视图融合进一个缓存嵌入——对我们 1–4 图的 bag 设定几乎是现成的工程答案。差异在于：它没有属性表这一路输入，也没有做「表格 → 图权重」的条件化。

### 3.3 主图 vs 辅图：被建模在哪里

分三个层次看，结论是「工程侧做得多，预训练侧做得少」：

- **数据/系统层**：AGPIS 把 primary image selection、去重、合规检测拆成独立模块；arXiv:1811.07996 直接把一商品多图当集合去优化数量、质量与顺序。这两篇都承认主图与其余图不等价，但产出的是「一个更好的图序列」，不是表征。
- **对齐目标层**：只有 Factorized Transport 把主/辅差异写进了训练目标（强调主视图、随机采样辅视图）。它同时也解释了为什么这个差异值得建模：现有 VLM「只对齐标题与主图，忽略非主图与辅助文本视图」。
- **预训练 + 表格层**：**空**。TIP 与整条表格-图像谱系都在单图上做对比。

### 3.4 属性引导注意力：成熟，但从不跨图

AG-MAN（IEEE Access 2024）是这条线最干净的例子：属性引导的多级注意力模块，用来「提取更准确的属性专属表示」，全部作用在**单张图的特征层级与区域**上。车辆 re-ID 的两支（view-aware attribute-guided、multi-view fusion attribute network）把「多视角」与「属性」放在一起，但它们是有监督的 re-ID 任务，视角是固定相机视角而非「主图/细节图」，且不涉及属性表作为独立模态。

所以「属性做条件去加权不同图」在电商场景**没有现成工作**。唯一做到「用表格/属性生成图权重」的是医学多图的 HyperAdAgFormer（超网络按表格生成聚合参数，见角度 B），它有监督、非对比、非预训练。这给了我们一个清晰的定位：**把「表格条件化的图权重」从有监督 MIL 搬到 bag 级对比预训练**，是机制上的新组合。

### 3.5 图文检索里的多图商品

这一支的教训比方法更值钱：

- Fashion-IQ（CVPR 2019）确立了「相对描述 + 派生属性标签」的标注范式——查询不是「找这件衣服」，而是「找这件但袖子更长」。若我们的 bag 要引入属性条件，这类标注逻辑可以借鉴。
- Logit-Attention Divergence（2026）指出多图输入存在严重**位置偏置**：预测被输入顺序主导，而模型内部的注意力图其实是对的。含义是：多图模型看起来「用上了所有图」，实际上可能只用了第一张。对我们尤其危险——如果 bag 里主图永远排在第一位，模型很可能退化成「只用主图」，那 bag 化就白做了。**必须做置换不变性或顺序消融**来证明多图真的被用了。

### 3.6 表格-图像预训练谱系怎么处理多图

TIP、MMCL、CITab、RoVTL 四篇在摘要层面**都没有多图聚合**：它们各自解决表格缺失（RoVTL 的 0%–100% 可用性）、列头语义（CITab）、标签作为特征（MMCL）、跨模态交互（TIP）。RoVTL 甚至在 DVM-CAR 上验证过泛化性，但依然是单图。这条谱系的贡献是**把表格侧做扎实**（缺失、增广、列语义），把多图留给了我们。

### 3.7 二手车/车辆域

DVM-CAR 之后的工作分成两类：一类把它当**验证集**（MMCL 的泛化性实验、RoVTL 的自然图像域扩展），一类在它上面做**新任务**（KGV 的分布偏移 + 知识图谱先验）。没有一篇回到原始的多图结构。车辆 re-ID 的多视角方法虽然处理多图，但任务、监督与数据都不同，只能借机制不能借结论。

---

## ④ 三个问题的回答

### 问题 1：电商侧「一个商品多图 + 属性表」的预训练，图像是怎么聚合的？有没有用属性做条件去加权不同图？

**聚合方式**：主流是「不聚合」——预处理阶段选一张主图或去重（AGPIS、TIP），把多图问题在数据层消掉。真正聚合的只有两处：MIVC 用置换不变网络把变长图集压成一个向量（但用于下游 VQA/分类/描述，不是对比预训练），Factorized Transport 在推理期把全部视图融合成单一缓存嵌入、训练期用「主视图 + 随机采样辅视图」控制成本。M5Product 是商品级 1:1，多图不进目标函数。

**属性条件加权**：**没有找到跨图的属性条件化加权**。可以明确排除的三类：
- 属性引导注意力（AG-MAN、车辆 re-ID 系列）作用在单图内部的区域/层级，不是给不同图分配权重；
- M5Product 的 SCALE 自适应融合权重是**模态级**（图/文/表/视频/音频），不是图级；
- Factorized Transport 区分主/辅视图，但依据是视图角色与随机采样，不是属性条件，且没有属性表这一路输入。

唯一做到「表格 → 图权重」的是医学多图的 HyperAdAgFormer（有监督 MIL、非对比、非预训练）。因此我们的「表格条件化的 bag 内图加权 + 对比预训练」在电商侧是空白，在医学侧也只有非预训练版本。

### 问题 2：「主图与细节图信息量不同」有没有被显式建模？在预训练还是下游？

**有，但分布很不均衡**：

- **下游/系统侧，做得早且彻底**：AGPIS（KDD 2022）把主图选择、去重、不合规检测拆成独立模块，服务 150 万商品；arXiv:1811.07996（IEEE BigData 2018）把一商品多图当集合，优化「数量 + 质量 + 顺序」。两篇都承认主图与其余图不等价。
- **预训练侧，只有一篇**：Factorized Transport（WSDM'26）在训练目标里强调主视图、随机采样辅视图，并在推理期融合。这是目前唯一把「主辅差异」写进对齐目标的工作。
- **预训练 + 属性表侧：没有。** TIP 与整条表格-图像谱系都是单图，主辅差异无从谈起。

一个必须注意的反面证据：Logit-Attention Divergence（2026）显示多图模型存在位置偏置，预测被输入顺序主导。这提示「模型自己会学出主图更重要」这一假设不成立——**不显式建模，模型很可能只是锁定第一张图**。这既是我们做显式建模的理由，也是审稿人会问的第一个问题。

### 问题 3：有没有把「多图商品」和「属性表」做成 bag 级对比预训练？最接近的是什么？

**没有。** 检索范围内（arXiv 全文搜索、OpenAlex、Crossref，覆盖到 2026 年）未发现任何一篇把「一条记录 = 多张图 + 一张属性表」作为对比预训练的 bag 单元。可以按四个必要条件逐一排除：

| 必要条件 | 满足它的工作 | 缺哪一条 |
|---|---|---|
| 一商品多图进目标函数 | MIVC、Factorized Transport | MIVC 不做对比预训练；Factorized Transport 无属性表 |
| 属性表作为独立模态 | M5Product、TIP、MMCL、CITab、RoVTL | 全部单图 1:1 |
| 表格条件化地加权不同图 | HyperAdAgFormer（医学） | 有监督 MIL、非对比、非预训练 |
| bag 级（而非样本级）对比目标 | MIL 系（ABMIL 等）与角度 D 的集合对比工作 | 无表格、无属性、非同源多视角商品图 |

**最接近的三篇，按接近程度排序**：

1. **Factorized Transport Alignment（arXiv:2512.18117，WSDM'26）**——最接近。它已经具备「多视图商品 + 主辅区分 + 训练期加权 + 推理期融合 + 两塔效率」的完整骨架，缺的正是**属性表这一路输入**与**对比式（而非 OT）目标**。我们的差异点必须落在「表格作为条件」上，而不是「多图」本身——否则会被认为是在它的基础上换了个对齐损失。
2. **MIVC（arXiv:2312.17109，WACV 2024）**——具备「变长图集 + 置换不变聚合 + 每图贡献度分析」，缺对比预训练与属性。
3. **M5Product（arXiv:2109.04275，CVPR 2022）**——具备「图 + 文 + 表」三模态齐全的电商数据与预训练框架，缺多图聚合。

因此我们的新颖性主张应当精确表述为：**在 bag 级对比预训练中，用属性表条件化地加权 bag 内不同图像**——而不是「首次使用多图」。后者站不住。

---

## ⑤ 未核实 / 查不到

| 条目 | 状态 | 说明 |
|---|---|---|
| SQID: Shopping Queries Image Dataset（arXiv:2405.15190，eCom@SIGIR 2024） | 仅检索命中，**未读摘要，未入主表** | 编号来自 arXiv 搜索页命中，但未核对 abs 页；其「每商品是否多图」未确认，故不引用。 |
| ABO: Dataset and Benchmarks for Real-World 3D Object Understanding（arXiv:2110.06199，CVPR 2022） | DOI 已核验（10.1109/CVPR52688.2022.02045），**未读摘要，未入主表** | 属 3D 商品多视角数据，与「实拍多图 + 属性表」设定有差距，且本次未取摘要，故只在背景提及。 |
| VisRAG（arXiv:2410.10594） | 编号已核验，**未读摘要，未入主表** | 多页文档图像检索，作为「多图当 bag」的类比参考；非电商、无属性表。 |
| Code and Pixels / MT-CMTM（arXiv:2501.07304） | **未核实** | arXiv 搜索页命中，OpenAlex 按题名未命中，未读 abs 页。若引用 DVM-CAR 后续工作，建议改用已核验的 KGV（2410.15981）与 MMCL（2303.14080）。 |
| SuperFashion（arXiv:2606.10697） | **未核实** | 仅在检索结果中出现，未核到 abs 页与任何 DOI，不引用。 |
| TIGER-FG（arXiv:2605.18434）、Beyond Text（arXiv:2603.04836）、Product Review Image Ranking（arXiv:2308.05390） | 仅检索命中，**未核验** | 三条均未读 abs 页，不引用；若后续需要扩充「电商检索」一支，应优先核这三条。 |
| Shopping Queries Dataset / ESCI benchmark（arXiv:2206.06588） | 仅检索命中，**未核验** | 与多图无关（查询-商品相关性标注），本角度不需要。 |
| 「属性引导注意力用于跨图加权」的电商实例 | **检索未找到** | 这是一个**否定结论**，不是「未检索」：AG-MAN、车辆 re-ID 两支、M5Product 的 SCALE 都逐一读过摘要，均非跨图属性条件化。跨图条件化只出现在医学 MIL（HyperAdAgFormer），见角度 B。 |
| arXiv API 与 Semantic Scholar API | **不可用** | `export.arxiv.org/api/query` 持续返回 `unsupported content type "unknown"`（多次重试、含 id_list 与 ti:/abs: 各种查询全失败）；`api.semanticscholar.org` 全程 HTTP 429。核验改走 `arxiv.org/abs/<id>` 原文页 + OpenAlex 批量 DOI 查询（`filter=doi:A|B|C&select=title,doi,publication_year`），后者一次可核 8–14 个 DOI。 |

---

*本文件只覆盖「电商/产品多图 + 属性/结构化字段」这一角度。医学多视角 + 表格见 `docs/lit2/b_medical_bag.md`，集合/多对多对比目标见 `docs/lit2/d_set_contrastive.md`，撞车检索见 `docs/lit2/e_novelty_check.md`，图像-表格预训练谱系见 `docs/lit/c_image_tabular.md`。*
