# 角度 D：集合/多对多对应关系上的对比学习与噪声对应

> 调研对象：TIP（ECCV 2024, arXiv:2407.07582）的后续改造 —— 把「一条表格记录 + 1 张图」的样本改成「一条记录 + 1–4 张图」的 bag 级对比。
> 检索时间：本次会话；核验通道：`arxiv.org` 搜索页 / `abs` 页原文、OpenAlex API、Crossref API（arXiv API 与 Semantic Scholar API 本次全程被限流，见文末）。
> 表中带 `†` 的条目，机制列仅依据**标题 + 摘要**（未逐段读全文），其余条目有摘要原文或正文级信息支撑。

---

## ① 结论摘要

- **「一侧是集合、另一侧是单条结构化记录」的非对称多对一对比目标，没有人专门设计过。** 最接近的是 video-text 的 set 形式（Support-set bottlenecks、MIL-NCE），它们都是「文本单条 ↔ 视觉多片段」，但集合侧是**同质的时间片段**，不是「一张表格 + 若干视角不同的照片」。
- **现有 set 级方法都用「隐式选择」回避了部分相关**：MIL-NCE 对候选片段取 `max`，Support-set 用跨模态注意力从 support set 里取信息。它们没有「这张图与表格无关」这个显式标签，也不惩罚「把无关图当正样本」。
- **噪声对应（noisy correspondence）一族能搬，但要改层级**：NCR/BiCro/ReCon/Tri-Partition 处理的是**配对级二元噪声**（这对要么对要么错）；bag 场景是**实例级部分相关**（4 张图里 1 张对、2 张弱相关、1 张无关），需要把「配对是否可信」换成「每个 instance 的相关性权重」。
- **它们的共同假设在 bag 场景里有一条会直接失效**：主流方法依赖「小损失 = 干净」（co-teaching / 三分区 / 自精炼）。但在 DVM-CAR 里，**内饰图、局部细节图对表格的相似度天然就低**，会被判成噪声而被丢弃 —— 而它们恰恰是「每张图的特有视角信息」的来源。
- **共享-特有分解在「图像集合 + 表格」上没有现成工作。** 最接近的三条线是：DVCCA 的 shared/private 隐变量、多模态共享隐空间的理论（NeurIPS 2021）、以及 M5Product 的模态重要性自适应融合（有 table+image，但没有显式分解）。
- **多正样本一族（SupCon / Debiased / FNC / IFND）不能直接替代部分相关**：它们解决的是「多个样本都是正」或「负样本里混了正样本」，前提仍是**每个样本的标签是确定的**。
- **最大的实验陷阱是「多图收益 = 多正样本收益」**：`docs/reading-list.md` 记录的 Rand1LH 结论（随机只采一个正样本是很强基线）意味着，如果不做「随机取 1 张图」的强对照，bag 级对比的收益可能只是采样巧合。
- **文献里的真空地带很清楚**：`instance 级软相关性权重` + `bag 级共享/特有分解` + `近似重复记录作硬负样本` 三者的组合，目前没有对应工作。

---

## ② 文献表

| # | 标题 | 会议/年份 | arXiv/DOI | 问题设定 | 机制 | 需要额外标注/干净子集？ | 与我们的关系 |
|---|---|---|---|---|---|---|---|
| 1 | Supervised Contrastive Learning | NeurIPS 2020 | 2004.11362 | 有标签监督对比，一个 anchor 可对应多个正样本 | `L_out`：同类全部样本进分子，分母含全部负样本；`L_in` 为逐对形式，实验上 `L_out` 更好 | 需要类别标签 | 多正样本的基本形式。bag 内 1–4 图可当多正，但缺「部分正」概念 |
| 2 | Debiased Contrastive Learning | NeurIPS 2020 | 2007.00224 | 无标签，负样本里混有同类（假负样本） | 估计负样本中同类占比 ρ，从分母中减去该项的期望，给出下游分类泛化界 | 需估计 ρ（标签或估计器） | 直接对应「记录间近似重复」造成的假负样本 |
| 3 | Boosting Contrastive SSL with False Negative Cancellation (FNC) | arXiv 2020 | 2011.11765 | 假负样本的识别与剔除 | 用模型自身相似度识别假负并 cancel；无标签下在 ImageNet 1000 类中识别假负准确率 40%，1% 标签微调下 top-1 绝对 +5.8% | 无标签可用，少量标签更好 | 「同车型不同车 / 同车重复投放」= 假负，思路可借 |
| 4 | Incremental False Negative Detection (IFND) | ICLR 2022 | 2106.03719 | 训练过程中动态检测假负样本 | 增量式检测「新出现的」假负并显式剔除；指出语义概念越多假负危害越大 | 无需额外标注 | 重复记录的危害随训练阶段变化，静态阈值不够 |
| 5 | MIL-NCE（End-to-End Learning of Visual Representations from Uncurated Instructional Videos） | CVPR 2020 Oral | 1912.06430 | 视频-叙述文本，叙述与视频片段错配 | MIL 形式的 NCE：对候选片段集合取 `max` 作为该文本的匹配分数，反向亦然 | 无需额外标注 | **最接近「一侧是集合」**；但 max 是硬选择，无「无关」标签 |
| 6 | Support-set bottlenecks for video-text representation learning | ICLR 2021 spotlight | 2010.02824 | 一条文本 ↔ 一组片段（support set） | 用 support set 表示视频侧，文本经跨模态注意力从 support set 中取用信息；限制 support set 规模形成瓶颈，防止池化抹平与表征坍塌 | 无需额外标注 | **最接近「非对称多对一」**：单条文本 + 视觉集合，且显式避免池化 |
| 7 | Multi-modal Transformer for Video Retrieval (MMT) | ECCV 2020 spotlight | 2007.10639 | 视频的多专家特征（外观/运动/音频/OCR/人脸/场景）→ 单条文本 | 多模态 Transformer 把各专家 token 聚合为一个视频向量，再做对比 | 需预计算专家特征 | 「多源 → 单记录」的聚合先例，可类比「多图 → 单表格」 |
| 8 | Deep Variational Canonical Correlation Analysis (DVCCA) | arXiv 2016 | 1610.03454 | 两个视图的共享信息与各自私有信息 | 变分下界把隐变量分解为 shared latent + 每视图 private latent，shared 用于跨视图推断 | 无需标注 | 共享-特有分解的原型，可移植到 bag + 表格 |
| 9 | BiCro: Noisy Correspondence Rectification for Multi-modality Data via Bi-directional Cross-modal Similarity Consistency | CVPR 2023 | 2303.12419 | 图像-文本配对含噪声 | 双向跨模态相似度一致性（图→文 与 文→图 两个相似度矩阵应当一致），据此给软标签并修正训练 | 需噪声比例先验/阈值 | 配对级软标签；要搬到 bag 需降到 instance 级 |
| 10 | ReCon: Enhancing True Correspondence Discrimination through Relation Consistency for Robust Noisy Correspondence Learning † | CVPR 2025 | 2502.19962 | 噪声对应中区分真/假对应 | 不再只看相似度值，而看**样本间关系（relation）的一致性**来判真伪 | 无需干净子集 | 关系一致性可用于识别「与整条记录不一致的那张图」 |
| 11 | Disentangled Noisy Correspondence Learning † | arXiv 2024 | 2408.05503 | 噪声对应的解耦式处理 | 把模态内 / 模态间信息解耦后再判定噪声 | 无需干净子集 | 与「共享-特有」最接近的交叉点：解耦 + 判噪 |
| 12 | Negative Pre-aware for Noisy Cross-modal Matching † | arXiv 2023 | 2312.05777 | 假负样本与噪声对应同时存在 | 对负样本分布做先验感知/修正，避免把干净负样本当噪声剔除 | 需估计负样本纯度 | 同时处理假负与噪声对应，正对应我们的两类污染 |
| 13 | Robust Noisy Correspondence Learning via Self-Drop and Dual-Weight † | arXiv 2024 | 2412.06172 | 噪声对应下的鲁棒训练 | 自丢弃（self-drop）+ 双权重抑制噪声样本的梯度贡献 | 无需干净子集 | 权重机制可直接改造成 instance 级软权重 |
| 14 | Cross-modal Active Complementary Learning with Self-refining Correspondence † | arXiv 2023 | 2310.17468 | 噪声对应 + 主动学习 | 自精炼对应关系 + 双网络互补学习（co-teaching 式） | **依赖「小损失 = 干净」假设** | 「需要干净子集」的典型代表，是我们要警惕的那一类 |
| 15 | Noisy Correspondence Learning with Self-Reinforcing Errors Mitigation † | arXiv 2023 | 2312.16478 | 噪声对应中的误差自我强化 | 抑制自训练/EM 式交替优化中的误差累积 | 依赖早期模型的可靠性 | EM 式交替在 bag 场景的风险（早期权重一错就锁死） |
| 16 | Learning From Noisy Correspondence With Tri-Partition for Cross-Modal Matching † | IEEE TMM 2023/2024 | 10.1109/tmm.2023.3318002 | 把配对按可信度三分区 | 分为干净 / 不确定 / 噪声三类分别施加监督（细节未逐段核对） | 需阈值或分区比例 | 三分区可直接映射为 bag 内「相关 / 弱相关 / 无关」三档图 |
| 17 | Deep Evidential Learning with Noisy Correspondence for Cross-modal Retrieval † | ACM MM 2022 | 10.1145/3503161.3547922 | 用证据深度学习建模配对可信度 | 为每个样本对预测证据量（Dirichlet 分布），按不确定性加权 | 无需干净子集 | 不确定性权重是「instance 级软相关性」最自然的载体 |
| 18 | Attention-based Deep Multiple Instance Learning | ICML 2018 | 1802.04712 | bag 有标签、instance 标签未知 | 注意力池化（置换不变）给出每个 instance 对 bag 标签的贡献权重，兼顾可解释性 | 只需 bag 级标签 | **最直接对应**：bag 内哪张图重要由注意力学出，不需要图级标注 |
| 19 | M5Product: Self-harmonized Contrastive Learning for E-commercial Multi-modal Pretraining | CVPR 2022 | 2109.04275 | 5 模态（图像/文本/表格/视频/音频）电商预训练，含不完整配对与噪声 | 自适应特征融合：模态重要性由模态嵌入学出，调制跨模态对比学习与掩码任务 | 无需标注 | 已有「表格 + 图像」，但一条记录对应一个主模态组合，无 bag、无分解 |
| 20 | What Makes Multi-modal Learning Better than Single (Provably) | NeurIPS 2021 | 2106.04538 | 多模态为何能优于单模态（理论） | 证明共享隐空间的估计更准，从而总体风险更小；多模态 < 任一子集 | 理论工作 | 为「多图共享信息 → 更准的表格侧表征」提供理论依据 |
| 21 | Improving the Robustness of Dense Retrievers Against Typos via Multi-Positive Contrastive Learning | ECIR 2024 | 2403.10939 | 一个 query 有多个 typo 变体（天然多正） | 同时使用全部正样本做多正对比，优于「单正 + 多负」 | 无需标注 | 多正对比的直接实证；但其正样本是**全相关**的 |
| 22 | FILIP: Fine-grained Interactive Language-Image Pre-Training | arXiv 2021 | 2111.07783 | 图像-文本的细粒度（区域-词）对齐 | 用 patch 与 token 的最大相似度替代全局相似度，实现 late-interaction 式对比 | 无需标注 | 多粒度对齐；可把「图 ↔ 表格字段/cell」对齐下沉到字段级 |

---

## ③ 主题小节

### 3.1 多正样本与假负样本：解决的是「标签确定、只是正样本不止一个」

SupCon（2004.11362）把「同类全部样本」放进分子，是 bag 级对比最直接的形式化起点：如果 bag 内 4 张图都真与表格相关，那这就是一个标准的 4 正样本问题。Debiased CL（2007.00224）与 FNC（2011.11765）处理的是反向污染 —— 负样本里混进了同类。对 DVM-CAR 这非常关键：「同车型不同车」「同一辆车重复投放」在嵌入空间里必然很近，硬负采样（TIP 的 ITM 环节正好用困难负样本）会把它们推到远处，等于教模型忽略车型差异。IFND（2106.03719）进一步指出假负的危害随语义概念数增长，且需要**动态**检测 —— 重复记录在不同训练阶段的危害不同，静态阈值不够。

但这一族的前提是**标签确定**：一个样本要么是正、要么是负、要么是假负。bag 场景的问题不是这个，而是「这张图与表格相关到什么程度」的连续值。**SupCon 式多正无法表达「2 张强相关 + 1 张弱相关 + 1 张无关」**。

### 3.2 集合级对齐与非对称多对一：最接近的机制，但集合是同质的

MIL-NCE（1912.06430）是「一侧是集合」这一形式的最早清晰表述：一条叙述对应视频里的一段（未知是哪段），于是对候选片段取 `max`。它的 `max` 隐含了「只要有一段匹配就算匹配」，这在数学上等价于**存在量词**，正好对应「bag 里至少有一张图与表格相关」。

Support-set bottlenecks（2010.02824）更进一步：不再池化，而是让文本作为 query 从 support set 里**取用**信息，并通过限制 support set 规模形成瓶颈。这是「非对称多对一」在机制上最接近我们需求的方案 —— 单条文本侧、集合侧视觉，且避免了池化抹平。

MMT（2007.10639）提供的是「多源 → 单记录」的聚合先例（多专家特征 → 一个视频向量），可以类比「多图 → 一条表格记录」的编码侧设计。

**但这三条线都缺一件事**：集合内的元素被假定「要么相关、要么只是没被选中」，没有一个显式的「这张图与记录无关」的判定，也没有对「无关图被当正样本」的惩罚。video-text 里这个缺陷被时间连续性掩盖了（相邻片段总是相关的）；二手车广告里没有这个掩护。

### 3.3 噪声对应：能搬，但要换层级

这一族的工作量最大，也最成熟。按机制可以分四类：

- **相似度一致性/双向修正**：BiCro（2303.12419）用「图→文」与「文→图」两个相似度矩阵的一致性给软标签；ReCon（2502.19962）把判据从「相似度值」换成「样本间关系的一致性」。
- **分区/筛选**：Tri-Partition（10.1109/tmm.2023.3318002）把配对分成干净/不确定/噪声三档；ACL（2310.17468）用 co-teaching 式双网络互选「小损失」样本。
- **不确定性建模**：Evidential（10.1145/3503161.3547922）为每对预测证据量，按不确定性加权；Self-Drop & Dual-Weight（2412.06172）用双权重压制噪声梯度。
- **误差累积控制**：Self-Reinforcing Errors Mitigation（2312.16478）专门处理自训练/EM 交替中的误差放大。

搬过来的关键改动是**把「配对级二元噪声」换成「instance 级连续相关性」**：bag 的标签是「这条记录 + 这一组图」，噪声不发生在「bag 与表格之间」（bag 是我们自己组的，一定属于这条记录），而发生在「bag 内部的每张图与表格之间」。**这是文献里没有的位置**：噪声对应的所有工作都把噪声放在「样本对」这一层，没有放在「样本内部」这一层。最接近的是 MIL 的注意力权重（1802.04712），但那不是为噪声设计的，也没有「无关」这一档。

### 3.4 部分相关与软标签：MIL 是唯一现成的语言

Attention-MIL（1802.04712）是唯一「不需要 instance 标签、能给出每个 instance 权重」的标准工具：bag 有标签，注意力池化学出每张图的贡献。它的注意力权重可以直接读成「相关性」，而且置换不变 —— 正合 bag 的需求（bag 内图的顺序无意义）。

配合 MIL-NCE 的 `max` 与 Tri-Partition 的三档划分，可以拼出一个「连续权重 + 三档软标签」的监督形式。但要注意：MIL 的注意力是**为分类判据服务的**，不是为「相关性」服务的 —— 一张图可能因为「能帮助区分车型」而获得高权重，却与表格字段无关。这是要单独验证的点。

### 3.5 共享-特有分解：原型存在，但没人在「图像集合 + 表格」上做过

DVCCA（1610.03454）给出了最干净的形式：隐变量分成 shared（跨视图共享）与 private（每视图特有），用变分下界训练。多模态共享隐空间的理论（2106.04538）说明「共享隐空间估计更准 → 总体风险更小」，这为「多图共享信息提升表格侧表征」提供了正当性。

问题在于**「特有」在哪一侧**：在 DVCCA 里，每个视图有自己的 private latent；在我们的设定里，视觉侧本身是集合，特有的是**集合内的每张图**，而共享的是**整条记录**。这需要把「视图级 private」下沉成「实例级 private」—— 文献里没有这个形式。

最接近的三条线：DVCCA（视图级分解）、Disentangled Noisy Correspondence Learning（2408.05503，把解耦用于判噪，是「分解」与「噪声对应」的交叉）、M5Product（2109.04275，有 table+image 且学了模态重要性，但没有显式的共享/特有分离，且一条记录只对应一个主图组合）。

### 3.6 多粒度/层次化：从 token 到 bag 的三层对齐

可用的三层是：**token/patch 级**（FILIP 2111.07783，patch-token 最大相似度，可下沉到「图 ↔ 表格字段」）、**instance 级**（Attention-MIL 的实例权重、MIL-NCE 的 max）、**bag 级**（SupCon 式多正 / InfoNCE）。TIP 原本的「行级对称 InfoNCE + ITM + 表格掩码重建」已经隐含了行级粒度；bag 化之后需要显式决定这三层如何组合，而不是简单把 bag 池化成一个向量（池化会同时抹掉共享信息与特有视角，正是我们要避免的）。

---

## ④ 三个问题的回答

### Q1：「一个模态是集合、另一个模态是单条结构化记录」的非对称多对一对比目标，有没有专门设计过？机制是什么？

**没有专门设计过。** 检索范围内没有任何工作把「一条结构化记录（表格行）↔ 一组图」作为对比学习的基本样本单位。最接近的三个机制层级如下：

1. **MIL 式存在量词（MIL-NCE, 1912.06430）**：对集合元素取 `max`，语义是「至少有一个匹配」。机制最简单、最稳，但 max 不可导地丢掉其余元素的信息，且**对「无关元素」没有惩罚** —— 一个 bag 里 4 张图，只要有 1 张匹配，损失就饱和，剩下 3 张（包括无关的内饰图）的梯度信号被浪费。
2. **support-set 注意力瓶颈（2010.02824）**：文本作为 query 从 support set 取信息，support set 规模受限形成瓶颈。这是**唯一一个显式「用单侧去查询集合侧」**的机制，且避免了池化。搬到我们的场景，就是「表格行作为 query，从 1–4 张图的 token 集合里取用信息」，机制上可行度最高。但它的 support set 是同质片段，没有「部分元素与 query 无关」的建模，也没有「每个元素应有自己的表征」的要求。
3. **多专家聚合（MMT, 2007.10639）**：多源特征经 Transformer 聚合为单向量。它解决的是「异构源 → 单记录」，但聚合是**对称的、无选择的**，与我们的「部分相关」需求正交。

**结论**：机制上的空白在两点 ——（a）集合侧元素的**相关性权重**没有被建模；（b）单条结构化记录侧**没有被当作 query**（现有工作都是「文本当 query」，而表格行比自然语言更接近「一组字段的约束」，天然适合当 query 去检索图）。这两点合起来就是我们能立住的位置。

### Q2：噪声对应/部分相关的方法，能否直接搬到「bag 与表格」的预训练上？依赖什么假设？

**能搬，但不能直接搬 —— 至少有三条假设在 bag 场景下会失效。**

可以搬的部分：**instance 级软权重**的技术栈是现成的。Evidential（10.1145/3503161.3547922）的 Dirichlet 证据量、Self-Drop & Dual-Weight（2412.06172）的双权重、BiCro（2303.12419）的一致性软标签，都能改造成「每张图一个 0–1 相关性权重」的监督信号。Tri-Partition 的三档划分可以直接对应「相关 / 弱相关 / 无关」。

依赖的假设，逐条对照：

| 假设 | 出处 | 在 bag-表格场景下的状态 |
|---|---|---|
| **小损失 = 干净**（噪声样本初期损失大，可用小损失筛干净子集） | ACL 2310.17468、Tri-Partition、Self-Reinforcing 2312.16478 | **会失效**。内饰图/局部细节图对表格的相似度天然低，会被当成噪声剔除 —— 但它们正是「特有视角信息」的载体。这是最危险的一条。 |
| **噪声是配对级、二元、比例可控**（合成噪声常 20%–40%） | 全族通用 | **不成立**。我们的噪声在样本**内部**（bag 内哪张图相关），且是连续的、比例不可控（取决于广告主的拍摄习惯）。 |
| **相似度可比、噪声样本与干净样本可分** | BiCro、ReCon | **部分失效**。近似重复记录（同车型不同车）会让「无关图」与「另一条记录的图」相似度更高，判据会朝错误方向走。 |
| **需要干净子集或可靠初始化**（EM / 交替优化） | ACL、Self-Reinforcing | **风险高**。bag 里 1–4 张图，早期权重一错就锁死（Self-Reinforcing 正是讲这个）。 |
| **不需要额外标注** | Evidential、Self-Drop、ReCon | **成立**，这一点对我们有利 —— DVM-CAR 没有图级相关性标注，也不可能人工标。 |

**可操作的建议**：不要用「小损失」判据，改用**结构性判据** —— ReCon 的关系一致性（一张图与 bag 内其他图的关系，是否与它与表格的关系一致）比绝对相似度更稳；再叠加 bag 级弱监督（Attention-MIL 只需 bag 标签），把「哪些图相关」当隐变量，而不是当可筛选的噪声。同时必须做 **Rand1LH 式对照**（随机只取 1 张图），否则无法排除「多图收益只是多正样本收益」。

### Q3：共享-特有分解在「图像集合 + 表格」上有人做过吗？如果没有，最接近的是什么？

**没有。** 检索覆盖了 shared-specific / decoupled / disentangled / multi-view / modality-invariant 与 table / tabular / e-commerce 的组合，没有命中「图像集合 + 表格」的共享-特有分解工作。已有的分解工作都停在两个位置：

- **视图级分解**（DVCCA 1610.03454）：shared + 每视图 private。我们的视觉侧是集合，「private」应该落在**实例级**，这是它没有的形式。
- **模态级融合**（M5Product 2109.04275）：学了模态重要性（image/text/table/video/audio 的权重），但那是**融合权重**，不是「共享/特有」的分离；而且一条记录只对应一个图像主组合，没有 bag。

最接近的三条线，按接近程度排序：

1. **DVCCA（1610.03454）** —— 形式最接近，只差「把视图级 private 下沉为实例级 private」这一步。
2. **What Makes Multi-modal Learning Better than Single (Provably)（2106.04538）** —— 不是分解方法，但给出了「共享隐空间估计更准 → 风险更小」的定理，是「为什么要分解出共享部分」的理论依据。注意它的结论是「多模态 < 任一子集」，**并没有说「集合越大越好」**，这对「1–4 张图是否值得」是个中性甚至偏保守的信号。
3. **Disentangled Noisy Correspondence Learning（2408.05503）** —— 把解耦用于判噪，是「分解」与「噪声对应」唯一的交叉点，可以作为「用分解结果反推相关性权重」的先例。

**可行但未验证的组合**：DVCCA 式 shared/private 分解（shared 走 bag 级对比、private 保留每张图特有视角）+ Attention-MIL 的 instance 权重（学相关性）+ 重复检测（把近似重复记录挖成硬负样本，替代 TIP 现有的 ITM 困难负采样）。这三者各自都有文献支撑，**但组合起来是空的** —— 这是本报告能给出的最明确的技术空隙。

---

## ⑤ 未核实 / 查不到

| 条目 | 状态 | 说明 |
|---|---|---|
| NCR / RIN: *Learning with Noisy Correspondence for Cross-modal Matching*（Huang 等，NeurIPS 2021） | **无 arXiv / 无 DOI，未入主表** | arXiv 全标题搜索只命中一篇无关论文；OpenAlex 有 2021 年记录但 `doi: null`（NeurIPS proceedings 无 DOI）。该文在 `docs/lit/a_false_negatives.md` 中用 NeurIPS 官方页面核验，本文件不重复引用。 |
| Dense Contrastive Learning (DenseCL) | **未找到，不引用** | 记忆中的 `arXiv:2103.15923` 实为量子物理论文（*Floquet Engineering of Lie Algebraic Quantum Systems*, Phys. Rev. B）；未找到正确 ID，故不列入。 |
| BiCro 的 arXiv ID | **已纠正** | 记忆中 `2303.12458` 实为天体物理论文（*Nucleosynthesis in jet-driven and jet-associated supernovae*）；正确 ID 为 `2303.12419`，已核验。 |
| MISA / FactorCL 等经典共享-特有方法 | **未核验 ID，未列入** | 记忆中的 arXiv ID 未经验证，为遵守「不凭记忆编 ID」的要求，本节不给出编号。 |
| 「图像集合 + 表格」的共享-特有分解 | **本次检索未命中** | 只能说在本次检索词覆盖范围内不存在，不能断言绝对没有。 |
| arXiv API / Semantic Scholar API | **不可用** | `export.arxiv.org/api/query` 在两次成功后持续返回 `unsupported content type "unknown"`（限流）；`api.semanticscholar.org` 全程 HTTP 429。核验改用 `arxiv.org` 搜索页与 `abs` 页原文、OpenAlex API、Crossref API。 |

### 核验记录（本次实际调用）

- **arXiv 搜索页 / abs 页**（逐条确认 ID ↔ 标题 ↔ 作者 ↔ Comments 中的会议）：2004.11362、2007.00224、2011.11765、2106.03719、1912.06430、2010.02824、2007.10639、1610.03454、2303.12419、2111.07783、2502.19962、2408.05503、2412.06172、2312.05777、2312.16478、2310.17468、1802.04712、2109.04275、2106.04538、2403.10939。
- **Crossref**（确认 DOI ↔ 标题 ↔ 期刊/会议）：`10.1109/tmm.2023.3318002`（IEEE Transactions on Multimedia）、`10.1145/3503161.3547922`（ACM MM 2022）。
- **OpenAlex**（确认存在性）：*Learning with Noisy Correspondence for Cross-modal Matching*（2021，无 DOI，见上表）。
