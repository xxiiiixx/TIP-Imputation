# 角度 D：集合/多对多对应关系上的对比学习与噪声对应

> 调研对象：TIP（ECCV 2024, arXiv:2407.07582）的后续改造 —— 把「一条表格记录 + 1 张图」的样本改成「一条记录 + 1–4 张图」的 bag 级对比。
> 检索时间：本次会话。核验通道逐条记在文末「核验记录」，概括为：**23 条 arXiv 条目全部当场核验**——其中 **22 条由一次 `id_list` 批量查询**（`export.arxiv.org/api/query`，HTTP 200，`opensearch:totalResults` = 22，请求 URL 与逐条返回版本见文末，可直接重放）、**1 条（2211.12054）由 `search_query` 查询的返回条目核验**；**2 条 DOI 由 Crossref API 核验**。Semantic Scholar API 本会话请求均返回 HTTP 429（限流，与同工作区另一次成功调用不矛盾）。`arxiv.org` 的 HTML 页面只用于首次定位与纠错，**不作为核验依据**；OpenAlex 只用于未入主表的 NCR 存在性核查。
> 表中带 `†` 的条目，机制列**仅依据标题 + 摘要**（未逐段读全文），且机制描述可能包含超出摘要原文的推断；不带 `†` 的条目，机制列有摘要原文直接支撑。

---

## ① 结论摘要

- **「一侧是集合、另一侧是单条结构化记录」的非对称多对一对比目标，在本次检索词覆盖范围内未见专门设计。** 设定同构的工作有一篇（CLEVER，2211.12054：一袋图 → 一条关系结论，靠对比注意力选实例），但它是实例选择器而非 bag 级对比目标。其余最接近的是 video-text 的 set 形式（Support-set bottlenecks、MIL-NCE），它们都是「文本单条 ↔ 视觉多片段」，集合侧是**同质的时间片段**，不是「一张表格 + 若干视角不同的照片」。（这是关键词覆盖的结论，不是穷尽检索，命中数见文末检索式记录。）
- **现有 set 级方法都用「隐式选择」回避了部分相关**：MIL-NCE 用多示例式目标处理「叙述 ↔ 片段」的错配（该族常见实现是对候选取 `max`，摘要未逐字给出），Support-set 要求描述由其他 support 样本的视觉表示加权重建（摘要原文）。二者都没有「这张图与表格无关」这个显式标签，也都不惩罚「把无关图当正样本」。
- **噪声对应（noisy correspondence）一族能搬，但要改层级**：BiCro/ReCon/Tri-Partition（以及背景里的 NCR/RIN，未入主表）处理的是**配对级二元噪声**（这对要么对要么错）；bag 场景是**实例级部分相关**（4 张图里 1 张对、2 张弱相关、1 张无关），需要把「配对是否可信」换成「每个 instance 的相关性权重」。
- **它们的共同假设在 bag 场景里有一条会直接失效**：主流方法依赖「小损失 = 干净」（DNN 记忆效应筛选 / 三分区 / 双权重，见 NPC、Tri-Partition、Self-Drop）。但在 DVM-CAR 里，**内饰图、局部细节图对表格的相似度天然就低**，会被判成噪声而被丢弃 —— 而它们恰恰是「每张图的特有视角信息」的来源。
- **共享-特有分解在「图像集合 + 表格」上已有工作，但停在模态级，没到实例级。** DFPL（2606.05455，2026）已经把 shared-specific **原型**分解用在 image-tabular 上；MISA（2005.03545）是 modality-invariant/-specific **双子空间**、DVCCA（1610.03454）是 shared latent + 每视图 private latent（两者都不是「原型」）；三者都**不区分 bag 内哪张图属于 shared、哪张属于 specific** —— 这正是剩下的空位。
- **多正样本一族（SupCon / Debiased / FNC / IFND）不能直接替代部分相关**：它们解决的是「多个样本都是正」或「负样本里混了正样本」，前提仍是**每个样本的标签是确定的**。
- **最大的实验陷阱是「多图收益 = 多正样本收益」**：`docs/reading-list.md` 记录的 Rand1LH 结论（随机只采一个正样本是很强基线）意味着，如果不做「随机取 1 张图」的强对照，bag 级对比的收益可能只是采样巧合。
- **文献里的真空地带很清楚**：`instance 级软相关性权重` + `bag 级共享/特有分解` + `近似重复记录作硬负样本` 三者的组合，目前没有对应工作。

---

## ② 文献表

| # | 标题 | 会议/年份 | arXiv/DOI | 问题设定 | 机制 | 需要额外标注/干净子集？ | 与我们的关系 |
|---|---|---|---|---|---|---|---|
| 1 | Supervised Contrastive Learning † | NeurIPS 2020 | 2004.11362 | 有标签监督对比，一个 anchor 可对应多个正样本 | 摘要原文：**分析并比较了该损失的两个版本，指出其中表现更好的一版**；ImageNet ResNet-200 top-1 81.4%，比该架构此前最好结果高 0.8%。`L_out` / `L_in` 这两个命名、以及「分子为同类全部样本、分母含全部负样本」的具体形式，**属超出摘要的推断** | 需要类别标签 | 多正样本的基本形式。bag 内 1–4 图可当多正，但缺「部分正」概念 |
| 2 | Debiased Contrastive Learning | NeurIPS 2020 | 2007.00224 | 无标签，负样本里混有同类（假负样本） | 估计负样本中同类占比 ρ，从分母中减去该项的期望，给出下游分类泛化界 | 需估计 ρ（标签或估计器） | 直接对应「记录间近似重复」造成的假负样本 |
| 3 | Boosting Contrastive SSL with False Negative Cancellation (FNC) | arXiv 2020 | 2011.11765 | 假负样本的识别与剔除 | 用模型自身相似度识别假负并 cancel；无标签下在 ImageNet 1000 类中识别假负准确率 40%，1% 标签微调下 top-1 绝对 +5.8% | 无标签可用，少量标签更好 | 「同车型不同车 / 同车重复投放」= 假负，思路可借 |
| 4 | Incremental False Negative Detection (IFND) | ICLR 2022 | 2106.03719 | 训练过程中动态检测假负样本 | 增量式检测「新出现的」假负并显式剔除；指出语义概念越多假负危害越大 | 无需额外标注 | 重复记录的危害随训练阶段变化，静态阈值不够 |
| 5 | MIL-NCE（End-to-End Learning of Visual Representations from Uncurated Instructional Videos） † | CVPR 2020 Oral | 1912.06430 | 视频-叙述文本，叙述与视频片段错配 | 多示例（MIL）形式的 NCE：把一个文本与一组候选片段的匹配当作集合级目标来处理错配。**摘要只写到「capable of addressing misalignments」，没有出现「取 max」**；`max` 是该族的一般实现形式，属超出摘要的推断 | 无需额外标注 | **最接近「一侧是集合」**；若真是 max，则它是硬选择，无「无关」标签 |
| 6 | Support-set bottlenecks for video-text representation learning † | ICLR 2021 spotlight | 2010.02824 | 一条文本 ↔ 一组片段（support set） | 用 support set 表示视频侧：**每条描述需由其他 support 样本的视觉表示的加权组合重建**（摘要原文），support set 规模受限形成瓶颈，从而避免表征过度特化、迫使表征编码跨样本共享语义。**「跨模态注意力」的具体实现未逐段核对**，属推断 | 无需额外标注 | **最接近「非对称多对一」**：单条文本 + 视觉集合，且显式避免池化；其「重建需借用其他样本」的思路可直接对应 bag 内共享信息 |
| 7 | Multi-modal Transformer for Video Retrieval (MMT) † | ECCV 2020 spotlight | 2007.10639 | 视频的多模态特征 → 单条文本 | 多模态 Transformer 联合编码视频的不同模态，使各模态互相 attend，得到视频表示后做检索（摘要原文）；**「多专家 = 外观/运动/音频/OCR/人脸/场景」与「聚合是对称无选择的」均属推断，未逐段核对** | 需预计算各模态特征 | 「多源 → 单记录」的聚合先例，可类比「多图 → 单表格」 |
| 8 | Deep Variational Canonical Correlation Analysis (DVCCA) | arXiv 2016 | 1610.03454 | 两个视图的共享信息与各自私有信息 | 变分下界把隐变量分解为 shared latent + 每视图 private latent，shared 用于跨视图推断 | 无需标注 | 共享-特有分解的原型，可移植到 bag + 表格 |
| 9 | BiCro: Noisy Correspondence Rectification for Multi-modality Data via Bi-directional Cross-modal Similarity Consistency | CVPR 2023 | 2303.12419 | 图像-文本配对含噪声 | 双向跨模态相似度一致性（图→文 与 文→图 两个相似度矩阵应当一致），据此给软标签并修正训练 | 需噪声比例先验/阈值 | 配对级软标签；要搬到 bag 需降到 instance 级 |
| 10 | ReCon: Enhancing True Correspondence Discrimination through Relation Consistency for Robust Noisy Correspondence Learning † | CVPR 2025 | 2502.19962 | 噪声对应中区分真/假对应 | 不再只看相似度值，而看**样本间关系（relation）的一致性**来判真伪 | 无需干净子集 | 关系一致性可用于识别「与整条记录不一致的那张图」 |
| 11 | Disentangled Noisy Correspondence Learning † | arXiv 2024 | 2408.05503 | 噪声对应的解耦式处理；**多模态输入中固有的「噪声多对多」关系** | 把模态内 / 模态间信息解耦后再判定噪声；并**引入软匹配目标（soft matching targets）来建模多对多对应**（摘要原文） | 无需干净子集 | 两个交叉点：①解耦 ≈ 共享-特有；②**软匹配 + many-to-many 正是 bag 对表格要的形式**，但它仍是配对级、且多对多指跨模态样本集合而非 bag 内实例 |
| 12 | Negative Pre-aware for Noisy Cross-modal Matching † | arXiv 2023 | 2312.05777 | 假负样本与噪声对应同时存在 | 对负样本分布做先验感知/修正，避免把干净负样本当噪声剔除 | 需估计负样本纯度 | 同时处理假负与噪声对应，正对应我们的两类污染 |
| 13 | Robust Noisy Correspondence Learning via Self-Drop and Dual-Weight † | arXiv 2024 | 2412.06172 | 噪声对应下的鲁棒训练 | 自丢弃（self-drop）+ 双权重抑制噪声样本的梯度贡献 | 无需干净子集 | 权重机制可直接改造成 instance 级软权重 |
| 14 | Cross-modal Active Complementary Learning with Self-refining Correspondence † | NeurIPS 2023 | 2310.17468 | 噪声对应 + 互补学习 | 主动互补损失（ACL）+ 自精炼对应修正（SCC，带 momentum）；摘要指出已有方法「过度记忆/过拟合」与「修正不可靠」两个问题 | 无额外标注；**需可靠初始对应**。摘要**没有**明言按小损失筛样 | 代表「需可靠初始对应」这一风险；把它归为「小损失=干净」是我原先的过度归类，已改由 NPC / Self-Drop / SREM 承担该论据 |
| 15 | Noisy Correspondence Learning with Self-Reinforcing Errors Mitigation † | arXiv 2023 | 2312.16478 | 噪声对应中的误差自我强化 | 抑制自训练/EM 式交替优化中的误差累积 | 依赖早期模型的可靠性 | EM 式交替在 bag 场景的风险（早期权重一错就锁死） |
| 16 | Learning From Noisy Correspondence With Tri-Partition for Cross-Modal Matching † | IEEE TMM 2023/2024 | 10.1109/tmm.2023.3318002 | 把配对按可信度三分区 | 分为干净 / 不确定 / 噪声三类分别施加监督（细节未逐段核对） | 需阈值或分区比例 | 三分区可直接映射为 bag 内「相关 / 弱相关 / 无关」三档图 |
| 17 | Deep Evidential Learning with Noisy Correspondence for Cross-modal Retrieval † | ACM MM 2022 | 10.1145/3503161.3547922 | 用证据深度学习建模配对可信度 | 为每个样本对预测证据量（Dirichlet 分布），按不确定性加权 | 无需干净子集 | 不确定性权重是「instance 级软相关性」最自然的载体 |
| 18 | Attention-based Deep Multiple Instance Learning | ICML 2018 | 1802.04712 | bag 有标签、instance 标签未知 | 注意力池化（置换不变）给出每个 instance 对 bag 标签的贡献权重，兼顾可解释性 | 只需 bag 级标签 | **最直接对应**：bag 内哪张图重要由注意力学出，不需要图级标注 |
| 19 | M5Product: Self-harmonized Contrastive Learning for E-commercial Multi-modal Pretraining | CVPR 2022 | 2109.04275 | 5 模态（图像/文本/表格/视频/音频）电商预训练，含不完整配对与噪声 | 自适应特征融合：模态重要性由模态嵌入学出，调制跨模态对比学习与掩码任务 | 无需标注 | 已有「表格 + 图像」，但一条记录对应一个主模态组合，无 bag、无分解 |
| 20 | What Makes Multi-modal Learning Better than Single (Provably) | NeurIPS 2021 | 2106.04538 | 多模态为何能优于单模态（理论） | 证明共享隐空间的估计更准，从而总体风险更小；多模态 < 任一子集 | 理论工作 | 为「多图共享信息 → 更准的表格侧表征」提供理论依据 |
| 21 | Improving the Robustness of Dense Retrievers Against Typos via Multi-Positive Contrastive Learning | ECIR 2024 | 2403.10939 | 一个 query 有多个 typo 变体（天然多正） | 同时使用全部正样本做多正对比，优于「单正 + 多负」 | 无需标注 | 多正对比的直接实证；但其正样本是**全相关**的 |
| 22 | FILIP: Fine-grained Interactive Language-Image Pre-Training | arXiv 2021 | 2111.07783 | 图像-文本的细粒度（区域-词）对齐 | 用 patch 与 token 的最大相似度替代全局相似度，实现 late-interaction 式对比 | 无需标注 | 多粒度对齐；可把「图 ↔ 表格字段/cell」对齐下沉到字段级 |
| 23 | Disentangled Fine-Grained Prototype Learning for Incomplete Image-Tabular Classification（DFPL） | arXiv 2026（预印本） | 2606.05455 | 缺模态的 image-tabular 分类：如何在不完整模态下学细粒度表征 | ①SSPM 共享/模态特有**原型**建模，原型级解耦；②PFA 原型引导的细粒度对齐（原型级分布匹配 + 原型到类的语义对齐）；③CMA 类感知多尺度聚合（全局 + 原型两级） | 需要类别标签（监督分类），3 个 benchmark | **最接近的一篇**：shared-specific 已经落在 image-tabular 上，但分解单位是「模态/原型」，不是「bag 内的某张图」；它是分类不是对比预训练，也没有部分相关实例 |
| 24 | MISA: Modality-Invariant and -Specific Representations for Multimodal Sentiment Analysis | ACM MM 2020 (Oral) | 2005.03545 | 多模态情感分析中的模态鸿沟 | 每个模态投影到两个子空间：modality-invariant（学共性、缩小模态差）+ modality-specific（私有特征），再融合 | 需要任务标签（MOSI/MOSEI/UR_FUNNY） | 共享-特有的经典形式化；提供「不变子空间走对比、私有子空间留实例」的分解模板 |
| 25 | CLEVER: Visually Grounded Commonsense Knowledge Acquisition | AAAI 2023 | 2211.12054 | **一个实体对的「一袋图」→ 一条关系结论**，图实例无任何人工标注 | 远监督多示例学习：对袋内每张图用视觉-语言预训练模型编码，再用**对比注意力机制（contrastive attention）从袋中选出有信息量的实例**来概括实体关系；3.9 AUC / 6.4 mAUC 提升，与人类判断 0.78 Spearman | 只需远监督标签，**不需要图级标注** | **本次检索到的、与「bag 对单条记录」最同构的一篇**：同样是「一袋图 + 一条结构化结论」+ 隐式选实例。差别是它用对比**注意力**选实例（硬选择），没有 bag 级对比目标、没有共享/特有分解、记录侧是三元组而非表格 |

---

## ③ 主题小节

### 3.1 多正样本与假负样本：解决的是「标签确定、只是正样本不止一个」

SupCon（2004.11362）把「同类全部样本」放进分子，是 bag 级对比最直接的形式化起点：如果 bag 内 4 张图都真与表格相关，那这就是一个标准的 4 正样本问题。Debiased CL（2007.00224）与 FNC（2011.11765）处理的是反向污染 —— 负样本里混进了同类。对 DVM-CAR 这非常关键：「同车型不同车」「同一辆车重复投放」在嵌入空间里必然很近，硬负采样（TIP 的 ITM 环节正好用困难负样本）会把它们推到远处，等于教模型忽略车型差异。IFND（2106.03719）进一步指出假负的危害随语义概念数增长，且需要**动态**检测 —— 重复记录在不同训练阶段的危害不同，静态阈值不够。

但这一族的前提是**标签确定**：一个样本要么是正、要么是负、要么是假负。bag 场景的问题不是这个，而是「这张图与表格相关到什么程度」的连续值。**SupCon 式多正无法表达「2 张强相关 + 1 张弱相关 + 1 张无关」**。

### 3.2 集合级对齐与非对称多对一：最接近的机制，但集合是同质的

MIL-NCE（1912.06430）是「一侧是集合」这一形式的最早清晰表述：一条叙述对应视频里的一段（未知是哪段），于是用多示例目标让文本与候选片段集合对齐（该族常见实现是对候选取 `max`；`max` 这一具体形式属推断，摘要只写到「capable of addressing misalignments」）。若按 `max` 实现，它隐含「只要有一段匹配就算匹配」，等价于**存在量词**，正好对应「bag 里至少有一张图与表格相关」。

Support-set bottlenecks（2010.02824）更进一步：不再池化，而是让文本作为 query 从 support set 里**取用**信息，并通过限制 support set 规模形成瓶颈。这是「非对称多对一」在机制上最接近我们需求的方案 —— 单条文本侧、集合侧视觉，且避免了池化抹平。

MMT（2007.10639）提供的是「多源 → 单记录」的聚合先例（多专家特征 → 一个视频向量），可以类比「多图 → 一条表格记录」的编码侧设计。

**但这三条线都缺一件事**：集合内的元素被假定「要么相关、要么只是没被选中」，没有一个显式的「这张图与记录无关」的判定，也没有对「无关图被当正样本」的惩罚。video-text 里这个缺陷被时间连续性掩盖了（相邻片段总是相关的）；二手车广告里没有这个掩护。

### 3.3 噪声对应：能搬，但要换层级

这一族的工作量最大，也最成熟。按机制可以分四类：

- **相似度一致性/双向修正**：BiCro（2303.12419）用「图→文」与「文→图」两个相似度矩阵的一致性给软标签；ReCon（2502.19962）把判据从「相似度值」换成「样本间关系的一致性」。
- **分区/筛选**：Tri-Partition（10.1109/tmm.2023.3318002）把配对分成干净/不确定/噪声三档（† 细节未逐段核对）；CRCL/ACL（2310.17468）用主动互补损失 + 自精炼对应修正，需可靠初始对应，摘要未明言按小损失筛样；真正明言「记忆效应 = 小损失/高置信筛干净样本」的是 NPC（2312.05777）、Self-Drop（2412.06172）与 SREM（2312.16478）。
- **不确定性建模**：Evidential（10.1145/3503161.3547922）为每对预测证据量，按不确定性加权；Self-Drop & Dual-Weight（2412.06172）用双权重压制噪声梯度。
- **误差累积控制**：Self-Reinforcing Errors Mitigation（2312.16478）专门处理自训练/EM 交替中的误差放大。

搬过来的关键改动是**把「配对级二元噪声」换成「instance 级连续相关性」**：bag 的标签是「这条记录 + 这一组图」，噪声不发生在「bag 与表格之间」（bag 是我们自己组的，一定属于这条记录），而发生在「bag 内部的每张图与表格之间」。**这是文献里没有的位置**：噪声对应的所有工作都把噪声放在「样本对」这一层，没有放在「样本内部」这一层。最接近的是 MIL 的注意力权重（1802.04712），但那不是为噪声设计的，也没有「无关」这一档。

### 3.4 部分相关与软标签：MIL 是唯一现成的语言

Attention-MIL（1802.04712）是唯一「不需要 instance 标签、能给出每个 instance 权重」的标准工具：bag 有标签，注意力池化学出每张图的贡献。它的注意力权重可以直接读成「相关性」，而且置换不变 —— 正合 bag 的需求（bag 内图的顺序无意义）。

配合 MIL-NCE 的 `max` 与 Tri-Partition 的三档划分，可以拼出一个「连续权重 + 三档软标签」的监督形式。但要注意：MIL 的注意力是**为分类判据服务的**，不是为「相关性」服务的 —— 一张图可能因为「能帮助区分车型」而获得高权重，却与表格字段无关。这是要单独验证的点。

### 3.5 共享-特有分解：模态级已有人做（DFPL / MISA），实例级仍是空的

DVCCA（1610.03454）给出了最干净的形式：隐变量分成 shared（跨视图共享）与 private（每视图特有），用变分下界训练。多模态共享隐空间的理论（2106.04538）说明「共享隐空间估计更准 → 总体风险更小」，这为「多图共享信息提升表格侧表征」提供了正当性。

问题在于**「特有」在哪一侧**：在 DVCCA 里，每个视图有自己的 private latent；在我们的设定里，视觉侧本身是集合，特有的是**集合内的每张图**，而共享的是**整条记录**。这需要把「视图级 private」下沉成「实例级 private」—— 文献里没有这个形式。

最接近的几条线，按分解单位排序：**模态/原型级** —— DFPL（2606.05455）已经把 shared-specific **原型**分解直接做在 image-tabular 上（SSPM 共享/模态特有原型 + PFA 原型引导对齐），证明这条路在「表格 + 图像」上走得通，但分解单位是模态与原型，且是缺模态的监督分类、没有「部分实例相关」；MISA（2005.03545）提供 modality-invariant / modality-specific 双子空间的经典形式化。**视图级** —— DVCCA（1610.03454）。**交叉点** —— Disentangled Noisy Correspondence Learning（2408.05503）把解耦用于判噪。**有 table+image 但没分解** —— M5Product（2109.04275）学了模态重要性，不是共享/特有分离，且一条记录只对应一个主图组合。

### 3.6 多粒度/层次化：从 token 到 bag 的三层对齐

可用的三层是：**token/patch 级**（FILIP 2111.07783，patch-token 最大相似度，可下沉到「图 ↔ 表格字段」）、**instance 级**（Attention-MIL 的实例权重、MIL-NCE 的 max）、**bag 级**（SupCon 式多正 / InfoNCE）。TIP 原本的「行级对称 InfoNCE + ITM + 表格掩码重建」已经隐含了行级粒度；bag 化之后需要显式决定这三层如何组合，而不是简单把 bag 池化成一个向量（池化会同时抹掉共享信息与特有视角，正是我们要避免的）。

---

## ④ 三个问题的回答

### Q1：「一个模态是集合、另一个模态是单条结构化记录」的非对称多对一对比目标，有没有专门设计过？机制是什么？

**「把一条表格行 ↔ 一组图作为对比学习基本样本单位」这一具体形式，在本次检索词覆盖范围内未见。** 但有**一个设定同构的工作**，只是机制走的另一条路（关键词覆盖范围与命中数见文末「检索式记录」，非穷尽检索）。最接近的五个层级如下（编号 0–4）：

0. **袋级多示例 + 对比注意力（CLEVER, 2211.12054, AAAI 2023）**：输入就是「一个实体对的一袋图」，输出是一条结构化结论（关系），图实例**没有任何人工标注**，靠远监督 + 对比注意力从袋中挑出有信息量的实例。这是本次检索中**唯一与「一袋图 → 一条记录」同构**的设定。差别在于：它的对比注意力是**实例选择器**（硬选择、加权求和），不是 bag 级对比目标；记录侧是三元组而非多字段表格；也没有共享/特有分解。**它证明这个设定在别的任务上能跑通，但它没有回答「bag 级对比目标怎么设计」。**
1. **MIL 式存在量词（MIL-NCE, 1912.06430）**：把文本与片段集合的对齐做成多示例目标；该族常见实现是对集合元素取 `max`（此实现细节为推断，摘要未逐字给出），语义是「至少有一个匹配」。机制最简单、最稳，但 max 不可导地丢掉其余元素的信息，且**对「无关元素」没有惩罚** —— 一个 bag 里 4 张图，只要有 1 张匹配，损失就饱和，剩下 3 张（包括无关的内饰图）的梯度信号被浪费。
2. **support-set 注意力瓶颈（2010.02824）**：文本作为 query 从 support set 取信息，support set 规模受限形成瓶颈。这是**唯一一个显式「用单侧去查询集合侧」**的机制，且避免了池化。搬到我们的场景，就是「表格行作为 query，从 1–4 张图的 token 集合里取用信息」，机制上可行度最高。但它的 support set 是同质片段，没有「部分元素与 query 无关」的建模，也没有「每个元素应有自己的表征」的要求。
3. **多专家聚合（MMT, 2007.10639）**：多源特征经 Transformer 聚合为单向量。它解决的是「异构源 → 单记录」，但聚合是**对称的、无选择的**，与我们的「部分相关」需求正交。
4. **软匹配多对多（DisNCL, 2408.05503）**：摘要明写用「soft matching targets」建模「noisy many-to-many relationships」，是唯一在**目标函数层面**处理多对多的噪声对应工作。但它的「多对多」是跨模态**样本集合之间**的多对多（配对矩阵层面），不是「一个样本内部的多实例」，且没有 bag 概念。

**结论**：机制上的空白在两点 ——（a）集合侧元素的**相关性权重**没有被建模为 bag 级对比目标的一部分（CLEVER 有权重，但它服务于实例选择的注意力，不是对比损失）；（b）单条结构化记录侧**没有被当作 query**（现有工作都是「文本当 query」，而表格行比自然语言更接近「一组字段的约束」，天然适合当 query 去检索图）。这两点合起来就是我们能立住的位置。

### Q2：噪声对应/部分相关的方法，能否直接搬到「bag 与表格」的预训练上？依赖什么假设？

**能搬，但不能直接搬 —— 至少有三条假设在 bag 场景下会失效。**

可以搬的部分：**instance 级软权重**的技术栈是现成的。Evidential（10.1145/3503161.3547922）的 Dirichlet 证据量、Self-Drop & Dual-Weight（2412.06172）的双权重、BiCro（2303.12419）的一致性软标签，都能改造成「每张图一个 0–1 相关性权重」的监督信号。Tri-Partition 的三档划分可以直接对应「相关 / 弱相关 / 无关」。

依赖的假设，逐条对照：

| 假设 | 出处 | 在 bag-表格场景下的状态 |
|---|---|---|
| **小损失 = 干净**（噪声样本初期损失小/置信高，可用它筛干净子集） | **NPC 2312.05777**（明言用 DNN 记忆效应 + GMM 选高置信干净样本进记忆库）、**Self-Drop 2412.06172**（明言现有方法用记忆效应区分噪声并重加权）、**SREM 2312.16478**（同上）；Tri-Partition † 三档划分隐含此假设 | **会失效**。内饰图/局部细节图对表格的相似度天然低，会被当成噪声剔除 —— 但它们正是「特有视角信息」的载体。这是最危险的一条。 |
| **噪声是配对级、二元、比例可控**（合成噪声常 20%–40%） | 全族通用 | **不成立**。我们的噪声在样本**内部**（bag 内哪张图相关），且是连续的、比例不可控（取决于广告主的拍摄习惯）。 |
| **相似度可比、噪声样本与干净样本可分** | BiCro、ReCon | **部分失效**。近似重复记录（同车型不同车）会让「无关图」与「另一条记录的图」相似度更高，判据会朝错误方向走。 |
| **需要干净子集或可靠初始化**（EM / 交替优化） | ACL、Self-Reinforcing | **风险高**。bag 里 1–4 张图，早期权重一错就锁死（Self-Reinforcing 正是讲这个）。 |
| **不需要额外标注** | Evidential、Self-Drop、ReCon | **成立**，这一点对我们有利 —— DVM-CAR 没有图级相关性标注，也不可能人工标。 |

**可操作的建议**：不要用「小损失」判据，改用**结构性判据** —— ReCon 的关系一致性（一张图与 bag 内其他图的关系，是否与它与表格的关系一致）比绝对相似度更稳；再叠加 bag 级弱监督（Attention-MIL 只需 bag 标签），把「哪些图相关」当隐变量，而不是当可筛选的噪声。同时必须做 **Rand1LH 式对照**（随机只取 1 张图），否则无法排除「多图收益只是多正样本收益」。

### Q3：共享-特有分解在「图像集合 + 表格」上有人做过吗？如果没有，最接近的是什么？

**做过，但只到模态级；没有到「bag 内的实例级」。** 检索覆盖了 shared-specific / decoupled / disentangled / multi-view / modality-invariant 与 table / tabular / e-commerce 的组合，命中的分解工作按分解单位分三层：

- **实例级（我们要的）**：**没有命中**。没有任何工作把「bag 内哪张图承载与表格共享的信息、哪张图只提供特有视角」显式分解出来。
- **模态/原型级（最接近）**：
  - **DFPL（2606.05455）** —— 唯一一篇把 shared-specific 分解直接做在 **image-tabular** 上的工作：SSPM 把表征拆成共享原型与模态特有原型，PFA 再做原型引导的细粒度对齐。它证明了「表格侧 + 图像侧」的共享/特有分离是可行且有用的，但**分解单位是模态与原型，不是 bag 里的某一张图**；而且是缺模态的**监督分类**，不是对比预训练，也没有「部分实例相关」这个设定。
  - **MISA（2005.03545，ACM MM 2020 Oral）** —— modality-invariant / modality-specific 双子空间分解的经典形式化，是把「不变子空间拿去做跨模态对齐、私有子空间留住模态特性」写清楚的模板；但它面对的是单条对齐的多模态序列，没有集合。
- **视图级**：**DVCCA（1610.03454）** —— shared + 每视图 private 的隐变量分解，形式上最接近，只差「把视图级 private 下沉为实例级 private」这一步。

补充两条不是分解方法、但决定「要不要分解」的线索：

1. **What Makes Multi-modal Learning Better than Single (Provably)（2106.04538）** —— 给出了「共享隐空间估计更准 → 总体风险更小」的定理，是「为什么要分解出共享部分」的理论依据。注意它的结论是「多模态 < 任一子集」，**并没有说「集合越大越好」**，这对「1–4 张图是否值得」是个中性甚至偏保守的信号。
2. **Disentangled Noisy Correspondence Learning（2408.05503）** —— 把解耦用于判噪，是「分解」与「噪声对应」的交叉点，可作为「用分解结果反推实例相关性权重」的先例。

**结论**：DFPL 关掉了「image-tabular 上没人做过 shared-specific」这个说法，但没有关掉我们的空隙。剩下的空位精确表述为：**把 shared-specific 分解从「模态级」下沉到「bag 内实例级」，并且分解结果直接用作实例相关性权重、参与 bag 级对比**。可组合但未被验证的方案：MISA/DVCCA 式双子空间（shared 走 bag 级对比、specific 保留每张图特有视角）+ Attention-MIL 的 instance 权重（学相关性）+ 重复检测（把近似重复记录挖成硬负样本，替代 TIP 现有的 ITM 困难负采样）。三者各自都有文献支撑，**组合起来仍是空的**。

---

## ⑤ 未核实 / 查不到

| 条目 | 状态 | 说明 |
|---|---|---|
| NCR / RIN: *Learning with Noisy Correspondence for Cross-modal Matching*（Huang 等，NeurIPS 2021） | **无 arXiv / 无 DOI，未入主表** | arXiv 全标题搜索只命中一篇无关论文；OpenAlex 有 2021 年记录但 `doi: null`（NeurIPS proceedings 无 DOI）。该文在 `docs/lit/a_false_negatives.md` 中用 NeurIPS 官方页面核验。**本文件只作背景提及（见结论摘要 :13），不入主表、不作为任何结论的论据**。 |
| Dense Contrastive Learning (DenseCL) | **未找到，不引用** | 记忆中的 `arXiv:2103.15923` 实为量子物理论文（*Floquet Engineering of Lie Algebraic Quantum Systems*, Phys. Rev. B）；未找到正确 ID，故不列入。 |
| BiCro 的 arXiv ID | **已纠正** | 记忆中 `2303.12458` 实为天体物理论文（*Nucleosynthesis in jet-driven and jet-associated supernovae*）；正确 ID 为 `2303.12419`，已核验。 |
| MISA（原记「未核验」） | **已核验并补入主表 #24** | `arxiv.org/abs/2005.03545` 确认：Hazarika, Zimmermann, Poria，Comments = "Accepted at ACM MM 2020 (Oral Paper)"。 |
| FactorCL 等其他共享-特有方法 | **未核验 ID，未列入** | 记忆中的 arXiv ID 未经验证，为遵守「不凭记忆编 ID」的要求，不给出编号。 |
| 「图像集合 + 表格」的**实例级**共享-特有分解 | **本次检索未命中** | 模态/原型级已由 DFPL（2606.05455）命中；「bag 内哪张图属于 shared」这一实例级形式未命中。只能说在本次检索词覆盖范围内不存在，不能断言绝对没有。 |
| arXiv API / Semantic Scholar API 的可用性 | **arXiv API 最终成功，S2 全程限流** | `export.arxiv.org/api/query` 早期多次返回 `unsupported content type "unknown"`，但本轮以 22 个 id 的单次批量查询成功（HTTP 200，`totalResults` = 22，见下「核验记录」通道一），主表 22 条 arXiv 条目即由此核验；第 23 条（2211.12054）由 `search_query` 查询的返回条目核验。`api.semanticscholar.org` 本会话请求均 HTTP 429。`arxiv.org` HTML 页面仅用于首次定位与纠错，OpenAlex 仅用于本行的 NCR 存在性核查。 |

### 核验记录（本次会话实际调用，可复核）

**通道一 · arXiv API（22 条，一次 `id_list` 批量查询）**

请求原文（可直接重放）：

```
https://export.arxiv.org/api/query?id_list=2004.11362,2007.00224,2011.11765,2106.03719,1912.06430,2010.02824,2007.10639,1610.03454,2303.12419,2502.19962,2408.05503,2312.05777,2412.06172,2310.17468,2312.16478,1802.04712,2109.04275,2106.04538,2403.10939,2111.07783,2606.05455,2005.03545&max_results=30
```

响应：HTTP 200，`<opensearch:totalResults>` = **22**，返回 22 个 `<entry>`，与请求的 22 个 id 一一对应。

| 主表 # | arXiv ID | 返回版本 | 标题（API 返回原文） | 会议/年份字段 |
|---|---|---|---|---|
| 1 | 2004.11362 | v5 | Supervised Contrastive Learning | 无 comment/journal_ref（NeurIPS 2020 非本次 API 确认） |
| 2 | 2007.00224 | v3 | Debiased Contrastive Learning | journal_ref: NeurIPS (2020) |
| 3 | 2011.11765 | v2 | Boosting Contrastive Self-Supervised Learning with False Negative Cancellation | comment 仅代码链接 |
| 4 | 2106.03719 | v6 | Incremental False Negative Detection for Contrastive Learning | comment: ICLR 2022 |
| 5 | 1912.06430 | v4 | End-to-End Learning of Visual Representations from Uncurated Instructional Videos | comment: CVPR'2020 Oral |
| 6 | 2010.02824 | v2 | Support-set bottlenecks for video-text representation learning | comment: ICLR 2021 spotlight |
| 7 | 2007.10639 | v1 | Multi-modal Transformer for Video Retrieval | comment: ECCV 2020 spotlight |
| 8 | 1610.03454 | v3 | Deep Variational Canonical Correlation Analysis | 无（arXiv 预印本） |
| 9 | 2303.12419 | v2 | BiCro: Noisy Correspondence Rectification for Multi-modality Data via Bi-directional Cross-modal Similarity Consistency | comment: CVPR 2023 |
| 10 | 2502.19962 | v2 | ReCon: Enhancing True Correspondence Discrimination through Relation Consistency for Robust Noisy Correspondence Learning | comment: Accepted by CVPR2025 |
| 11 | 2408.05503 | v1 | Disentangled Noisy Correspondence Learning | 无 |
| 12 | 2312.05777 | v2 | Negative Pre-aware for Noisy Cross-modal Matching | comment: 9 pages, conference |
| 13 | 2412.06172 | v2 | Robust Noisy Correspondence Learning via Self-Drop and Dual-Weight | 无 |
| 14 | 2310.17468 | v2 | Cross-modal Active Complementary Learning with Self-refining Correspondence | comment: NeurIPS 2023 |
| 15 | 2312.16478 | v1 | Noisy Correspondence Learning with Self-Reinforcing Errors Mitigation | 无 |
| 18 | 1802.04712 | v4 | Attention-based Deep Multiple Instance Learning | comment: ICML 2018 paper |
| 19 | 2109.04275 | v5 | M5Product: Self-harmonized Contrastive Learning for E-commercial Multi-modal Pretraining | comment: CVPR2022 |
| 20 | 2106.04538 | v2 | What Makes Multi-modal Learning Better than Single (Provably) | comment: NeurIPS 2021 |
| 21 | 2403.10939 | v1 | Improving the Robustness of Dense Retrievers Against Typos via Multi-Positive Contrastive Learning | comment: ECIR 2024 |
| 22 | 2111.07783 | v1 | FILIP: Fine-grained Interactive Language-Image Pre-Training | 无 |
| 23 | 2606.05455 | v1 | Disentangled Fine-Grained Prototype Learning for Incomplete Image-Tabular Classification | 无（published 2026-06-03） |
| 24 | 2005.03545 | v3 | MISA: Modality-Invariant and -Specific Representations for Multimodal Sentiment Analysis | comment: ACM MM 2020 (Oral) |

**通道一b · arXiv API 单条（`search_query`，主表 #25）**：实际发了**两次**请求，都是 HTTP 200、`totalResults` 均为 2：

- 第一次（取第 1 条）：`https://export.arxiv.org/api/query?search_query=all:%22bag+of+images%22+AND+all:contrastive&max_results=1` → 返回 `2211.12054v2`，标题 `Visually Grounded Commonsense Knowledge Acquisition`，作者 Yuan Yao, Tianyu Yu, Ao Zhang, Mengdi Li, Ruobing Xie, Cornelius Weber, Zhiyuan Liu, Hai-Tao Zheng, Stefan Wermter, Tat-Seng Chua, Maosong Sun，comment: `Accepted by AAAI 2023`。**主表 #25 的题录以此条为准。**
- 第二次（为了看第 2 条）：同一 query 加 `&start=1&max_results=1` → 返回 `2108.02557v1`「Comparison of Lossless Image Formats」（无损图像格式比较，与本研究无关，弃用）。

**通道二 · Crossref（主表 2 条 DOI）**

| 主表 # | DOI | 确认到 |
|---|---|---|
| 16 | `10.1109/tmm.2023.3318002` | IEEE Transactions on Multimedia（Tri-Partition） |
| 17 | `10.1145/3503161.3547922` | ACM MM 2022（Evidential） |

**通道三 · Semantic Scholar**：本会话对该 API 的请求全部返回 HTTP 429（限流）。同工作区 `docs/lit2/e_novelty_check.md` 记录过另一次成功的 S2 调用，两者不矛盾——429 表示当时被限流，不表示 API 永久不可用。**主表 25 条均不依赖 S2。**

**通道四 · `arxiv.org` HTML 页面（仅用于首次定位与纠错）**：用于最初发现条目、纠正两处错误 ID（BiCro 记忆中的 `2303.12458` 实为天体物理论文，正解 `2303.12419`；DenseCL 记忆中的 `2103.15923` 实为量子物理论文，弃用），以及 #23/#24/#25 的首次发现。**这些条目的最终题录一律以上表「通道一」/「通道一b」的 API 返回为准**，HTML 页面不作为核验依据。

**OpenAlex**：只用于**未入主表**的 NCR/RIN（NeurIPS 2021，无 DOI）存在性核查，不构成主表任何条目的核验通道。

**关于 arXiv API 的可用性波动（如实记录）**：本会话对该端点的调用并非始终成功——早期多次返回 `Error: unsupported content type "unknown"`，随后以 22 个 id 的单次批量查询成功（即通道一）。同工作区 `docs/plan/bag-direction.md:168` 的「本轮 arXiv API 全程不可用」指它自己那一轮，与本轮这一次成功不矛盾。本文件不再声称「前两次成功」这类无法复核的次数。

**检索式记录（用于支撑 Q1/Q3 的「未命中」结论）**

第一轮用 `arxiv.org/search?searchtype=all&size=25` 做的**发现式**查询词（当时未记录命中数，属记录缺陷，如实标注）：`noisy correspondence cross-modal`、`noisy correspondence`、`set contrastive learning`、`shared specific multimodal`、`image tabular contrastive`、`partial correspondence`、`multi-instance contrastive`、`hierarchical contrastive image text`、`many-to-one contrastive`、`bag level contrastive`。

第二轮改用 **arXiv API `search_query`** 重放最吃重的几条，**命中数逐条记录**。可重放形式：`https://export.arxiv.org/api/query?search_query=<query>&max_results=1` 只读 `opensearch:totalResults`（想核题名就把 `max_results` 调到 ≥ totalResults，下表括号里记了每次实际用的值）：

| 查询 | `totalResults` | 本次实际参数 | 命中内容与判定 |
|---|---|---|---|
| `all:"bag level contrastive"` | **0** | `max_results=3` | 该说法在 arXiv 全库不存在 |
| `all:"many-to-one contrastive"` | **3** | `max_results=3` | 2511.12079（点云量化）、2503.18407（VTD-CLIP）、2302.04607（弱监督行人搜索）。**三篇都不是「bag 对记录」目标**；其中 VTD-CLIP 摘要原文出现 `many-to-one contrastive alignment between visual and textual embeddings in multimodal pretraining`，即把 many-to-one 对比对齐当作**多模态预训练的既有性质**来引用，反向支持「该性质存在但无人专门设计目标」（此句引自 API 返回的 `summary` 字段，属摘要级证据） |
| `all:"set contrastive learning"` | **1** | `max_results=1` | 2404.17606 SetCSE：句向量集合上的 inter-set 对比，**不是图像集合** |
| `all:"bag of images" AND all:contrastive` | **2** | `max_results=1` + `start=1&max_results=1` | **2211.12054 CLEVER（相关，已入主表 #25）**；2108.02557（无损图像格式比较，无关） |

**说明**：这是关键词覆盖，不是穷尽检索；「未命中」只在本检索词与上述命中数范围内成立。第一轮那 10 个词的命中数未记录，因此它们的「未命中」判断强度低于表中四条。
