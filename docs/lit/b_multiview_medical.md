# 角度 B:多实例/多视角医学影像与表格

> 调研问题:在"图像 + 结构化表格"的医学预训练里,有没有已发表工作把**一条表格记录对应多张图像**("一表多图")显式建模进对比学习目标,并报告收益?
> 背景设定:TIP(ECCV 2024, arXiv:2407.07582)的 ITC 是行级对称 InfoNCE,一行图 ↔ 一行表;UK Biobank 心脏 MRI 一个受试者有多张 2D 切片却按行一对一配对,DVM-CAR 用 `*_all_views` 让同一广告的多视角图共享一行表格 ⇒ 同一记录的图/表在 batch 内互为负样本(错误负样本)。
> 本文件只记录**实际检索并核实过**的文献。核实方式:arXiv API 元数据(题名/作者/年份/DOI)+ 能取到全文的读全文(ViTa、MaMA),取不到全文的仅据摘要并对方法细节保守表述。

## 结论

**一句话:没有任何已发表工作把"一条表格记录 ↔ 它的多张图像"写成显式的多正样本对比目标、并在该设定下报告收益。"先聚合再 1:1"是这条路线上成熟的替代解,多正样本只在乳腺 X 线的图文设定里被用过一次(且是"复制成多条 1:1"而非真正的一般化多正样本)。所以空白是真的,但比"完全没人碰"窄,而且必须正面打败聚合基线。**

分三层说:

1. **同一设定(UKB 心脏 MRI + 表格)上没人做多正样本。** 最直接的 ViTa(MedIA 2025,arXiv:2504.13037)用 42,000 名 UKB 受试者、6 个短轴 + 3 个长轴切片(每片 50 帧)+ 117 项表格特征,做法是**把所有切片 token 平均池化成一个向量,再与表格向量做行级对称 InfoNCE**。也就是说"一表多图"的矛盾不是用损失解决的,而是**用聚合消灭掉**——池化后每条记录只剩一个向量,batch 内不再有同记录互相为负的可能。MEDFORM(CT 多切片,arXiv:2501.13277)同样是"MIL 处理切片 → 跨模态对比"。这与 TIP 的差别不在损失形式,而在"是否先聚合"。
2. **唯一把"共享同一条表格派生文本 ↔ 同一检查的多张图像"显式放进对比目标的是 MaMA(IPMI 2025,arXiv:2409.18119),有收益。** 它的报告模板**由表格数据自动生成**,并且明确把同一 study 内的另一张视角图采样为正样本,对原图与采样图**同时**算对称图文 InfoNCE,再叠一个"同 study 图像—图像"对比项。EMBED 上 BI-RADS 线性探测 bACC 39.75 / AUC 77.50,优于 MM-MIL 的 35.11 / 76.12。这是"一表多图当多正样本"方向唯一的可行性证据。
3. **但 MaMA 只解决了这件事的一半,且设定不同。** (a) 它是**图—文**,表格要先模板化成报告,不是图—表;(b) 每步只多采一张视角图,等价于"把一行复制成两条 1:1 项相加",不是对整组图做多正样本 InfoNCE;(c) 它没有处理"同一记录内的图仍可能互为负样本"的一般形式,也没有在多切片心脏 MRI 上验证。真正的一般化形式(bag 级对比、多正样本 InfoNCE、SupCon 式全正样本同时入账)在医学图—表预训练里**尚未被验证**。

## 文献条目

分类标签说明:**【聚合】** = 多图先汇聚成一个表示再配对;**【多正】** = 多张图/多视角被显式当作同一 anchor 的多个正样本。

### A. 多实例学习(MIL)的聚合机制 —— "多张图 → 一个表示"的技术底座

**1. Attention-based Deep Multiple Instance Learning**
Maximilian Ilse, Jakub M. Tomczak, Max Welling. ICML 2018.
[arXiv:1802.04712](https://arxiv.org/abs/1802.04712)
MIL 注意力聚合的定义性工作:把"一组实例 → 一个 bag 表示"写成置换不变的注意力加权和,注意力权重即实例贡献。**这是"多切片/多视角 → 单条记录"聚合的默认做法,也是本方案最直接的基线组件。**【聚合:attention pooling】

**2. Data Efficient and Weakly Supervised Computational Pathology on Whole Slide Images (CLAM)**
Ming Y. Lu, Drew F. K. Williamson, Tiffany Y. Chen, Richard J. Chen, Matteo Barbieri, Faisal Mahmood. Nature Biomedical Engineering 2021.
[arXiv:2004.09666](https://arxiv.org/abs/2004.09666)
在注意力 MIL 上再加实例级聚类约束,只用 slide 级标签训练。说明"一个 bag 多实例"可以完全靠 bag 标签驱动——与本问题里"一条表格记录对应多张图"的弱监督结构同构。**【聚合:attention MIL + instance clustering】**

**3. TransMIL: Transformer based Correlated Multiple Instance Learning for Whole Slide Image Classification**
Zhuchen Shao, Hao Bian, Yang Chen, Yifeng Wang, Jian Wang, Xiang Ji, Yongbing Zhang. NeurIPS 2021.
[arXiv:2106.00908](https://arxiv.org/abs/2106.00908)
指出注意力 MIL 丢掉了实例之间的相关性,用 Transformer 建模 bag 内实例关系(CAMELYON16 AUC 93.09%)。若把 UKB 一个受试者的 9 个切片当成 bag,"切片之间如何交互"有现成方案。**【聚合:Transformer correlated MIL】**

**4. Dual-stream Multiple Instance Learning Network for Whole Slide Image Classification with Self-supervised Contrastive Learning (DSMIL)**
Bin Li, Yin Li, Kevin W. Eliceiri. CVPR 2021 (oral).
[arXiv:2011.08939](https://arxiv.org/abs/2011.08939)
双流 MIL(实例流 + bag 流,可训练距离度量)+ 实例级自监督对比预训练,与全监督差距 <2%。**"实例级对比 + bag 级聚合"放进同一条管线的早期样例**——正是"切片级保留细节 + bag 级对齐"这一组合思路的先例。**【聚合 + 实例级对比】**

### B. MIL 与多模态表征学习的接口 —— 把"一表多图"写成 bag 级目标的依据

**5. Using Multiple Instance Learning to Build Multimodal Representations**
Zhenbang Wang, Kevin Wells, Samantha Berkowitz, Steven Horng, Polina Golland. IPMI 2023.
[arXiv:2212.05561](https://arxiv.org/abs/2212.05561) · [DOI 10.1007/978-3-031-34048-2_35](https://doi.org/10.1007/978-3-031-34048-2_35)
**最该引的方法学依据**:把图文多模态表征学习正式接入 MIL 框架,给出覆盖多种多模态做法的置换不变打分函数一般形式,并由此派生一个新的对比学习目标,在多个医学下游任务上优于现有做法。它说明"多实例对比"不是工程技巧,而有理论位置——"一条表格记录 ↔ 多张图"可以写成 bag 级打分而非行级配对。**【框架层:置换不变打分 + 新对比目标】**

**6. GECKO: Gigapixel Vision-Concept Contrastive Pretraining in Histopathology**
Saarthak Kapse, Pushpak Pati, Srikar Yellapragada, Srijan Das, Rajarsi R. Gupta, Joel Saltz, Dimitris Samaras, Prateek Prasanna. 2025.
[arXiv:2504.01009](https://arxiv.org/abs/2504.01009)
双分支 MIL 预训练:一支把 patch 聚合为 WSI 级深度嵌入,另一支把"概念先验"(patch 与病理概念文本的相似度)聚合为 WSI 级概念嵌入,两者做对比以预训练整个双分支。**证明"A 侧是 bag、B 侧是 bag 派生量"可以直接做 bag 级对比,不必逐实例配对**;有转录组数据时还能接入第三种模态。**【聚合 + bag 级对比】**

### C. 图像 + 结构化表格/临床数值的预训练 —— 与本问题同一设定

**7. Best of Both Worlds: Multimodal Contrastive Learning with Tabular and Imaging Data**
Paul Hager, Martin J. Menten, Daniel Rueckert. CVPR 2023.
[arXiv:2303.14080](https://arxiv.org/abs/2303.14080)
自称首个"用图像 + 表格做自监督对比以训练单模态编码器"的框架(SimCLR + SCARF),在 40,000 名 UKB 受试者的心脏 MR + 120 项临床特征上预测心梗与冠心病风险,**同一框架还在 DVM-CAR 上验证**,并提出"把标签当特征"(LaaF)。**TIP 的直接前身,也是"一表一行图"范式的来源**:每受试者取单个(心中部短轴)切片、1:1 配表,假负样本问题在此处尚未暴露。**【聚合:无,单切片 1:1】**

**8. MEDFORM: A Foundation Model for Contrastive Learning of CT Imaging and Clinical Numeric Data in Multi-Cancer Analysis**
Daeun Jung, Jaehyeok Jang, Sooyoung Jang, Yu Rang Park. 2025.
[arXiv:2501.13277](https://arxiv.org/abs/2501.13277) · 代码 [DigitalHealthcareLab/25MultiModalFoundationModel](https://github.com/DigitalHealthcareLab/25MultiModalFoundationModel)
按摘要原文:"MEDFORM efficiently processes CT slice through multiple instance learning (MIL)",双阶段预训练——先用 SimCLR 自监督训切片特征提取器,再做 CT 与临床数值的跨模态对比;肺癌 141,171 切片 / 乳腺癌 8,100 / 结直肠癌 10,393,少样本下稳健。**是"一条临床数值记录 ↔ 多张 CT 切片"最直接的预训练实例,但路径仍是"先 MIL 聚合,再做(行级)跨模态对比",没有把同记录的切片当多正样本。**【聚合:MIL + 跨模态对比】

**9. Towards Cardiac MRI Foundation Models: Comprehensive Visual-Tabular Representations for Whole-Heart Assessment and Beyond (ViTa)**
Yundi Zhang, Paul Hager, Che Liu, Suprosanna Shit, Chen Chen, Daniel Rueckert, Jiazhen Pan. Medical Image Analysis 2025.
[arXiv:2504.13037](https://arxiv.org/abs/2504.13037) · DOI 10.1016/j.media.2025.103756 · 代码 [Yundi-Zhang/ViTa](https://github.com/Yundi-Zhang/ViTa)
**与本问题设定重合度最高的一篇**:42,000 名 UKB 受试者,6 个短轴 + 3 个长轴 2D 切片(每片 50 帧)+ 117 项表格特征(含影像派生表型)。三阶段:① 多视角 MAE(切片按 8×8×5 三维 patch、70% 掩码,并把"第几片/长轴还是短轴"编进位置编码);② "**we apply average pooling to both imaging and tabular embeddings**"之后再算 CLIP 式对称 InfoNCE(图像→表格与表格→图像两项,λ=0.5,batch 256);③ 全量微调做表型回归/分割/心脏代谢疾病分类。
**它是"用池化消灭假负样本"路线的代表作**:池化后每个受试者只有一个向量,行级 InfoNCE 天然不会让同一受试者的切片互相为负。同时其 Stage I 的 batch size 只有 2、Stage II 才 256——这说明对比阶段的 batch 组织方式也是可调的设计变量。**【聚合:average pooling + 行级 1:1 InfoNCE】**

**10. Hypernetwork-Based Adaptive Aggregation for Multimodal Multiple-Instance Learning in Predicting Coronary Calcium Debulking (HyperAdAgFormer)**
Kaito Shiku, Takuya Seo, Takayuki Matoba, Akihiro Hino, Yasuhiro Nakano, Ryoma Bise. IEEE ISBI 2026.
[arXiv:2601.21479](https://arxiv.org/abs/2601.21479) · 代码 [Shiku-Kaito/HyperAdAgFormer](https://github.com/Shiku-Kaito/HyperAdAgFormer)
用超网络**按该病人的表格数据自适应调制其 CT 切片的聚合方式**——是"表格反过来决定多图怎么聚合"的显式建模。注意它是**有监督任务模型,不是预训练、不是对比学习、没有多正样本**;但它是"表格与多图之间存在细粒度对应、聚合不该一刀切"的直接证据。**【聚合:表格条件化 MIL 聚合】**

### D. 最接近"一表多图 = 多正样本"的已发表做法

**11. MaMA: Multi-View and Multi-Scale Alignment for Contrastive Language-Image Pre-training in Mammography**
Yuexi Du, John A. Onofrey, Nicha C. Dvornek. IPMI 2025 (oral).
[arXiv:2409.18119](https://arxiv.org/abs/2409.18119) · 代码 [XYPB/MaMA](https://github.com/XYPB/MaMA)
**唯一在对比目标里显式处理"一条记录多张图"并报告收益的医学工作**,机制(§3.2 原文):"We define a study to include the data from the same imaging session for a patient, including one or more image-text pairs. For a random image-text pair, **we uniformly sample another image from the same study that the image belongs to as the positive sample**";并且"**we symmetrically compute L_VT for both v and the sampled view using the same caption**",即同一段文本同时作为两张图的 anchor;再加一个"同 study 图像—图像"对比项(同侧 ipsilateral 视角互为正样本)。而该文本是**由表格数据经模板自动生成的结构化报告**(乳腺密度、钙化、BI-RADS),并配 meta-information masking 增强。
结果(EMBED,BI-RADS 线性探测 100% 数据):MaMA bACC 39.75 / AUC 77.50,MM-MIL 35.11 / 76.12,CLIP 34.35 / 74.11,ConVIRT 31.27 / 74.03,MGCA 30.27 / 72.54,Mammo-CLIP-B5 24.25 / 69.61;零样本 31.04 / 74.83(最强基线 MGCA 26.55 / 63.76)。
**与本问题的差距**:它是图—文(表格须先模板化)、每步只多取一张视角(等价于把一行复制成两条 1:1 项相加)、没有 bag 级多正样本损失的一般形式、未在心脏 MRI 多切片上验证。**【多正:同一 anchor 的多条正样本对 + 图像—图像对比,不是池化】**

**12. REVEAL++: Differentiable Phenotypic Grouping for Vision-Language Retinal Modeling of Alzheimer's Disease Risk**
Ethan Elio Meidinger, Seowung Leem, Zeyun Zhao, Ruogu Fang. MICCAI 2026.
[arXiv:2606.19522](https://arxiv.org/abs/2606.19522)
UKB 视网膜图像 + 结构化临床风险档案;"风险档案相似的个体"被当作**多正样本对**——前一版 REVEAL 用离散硬分组,REVEAL++ 改成可微的连续相似度权重,做软多正样本对比,并优于离散分组式对比与常规视觉—语言基线。**它证明"正样本不该是硬标签"在多模态医学对比里确实有收益**,是从"复制 1:1"走向"连续多正样本"的方法学跳板。**【多正:soft multi-positive,非聚合】

### 其他已核实、未单列的相关文献(供交叉引用)

- **PTACL: Global and Local Contrastive Learning for Joint Representations from Cardiac MRI and ECG** — Selivanov et al., MICCAI 2025, [arXiv:2506.20683](https://arxiv.org/abs/2506.20683) — 病人级(global)+ 时序级(local)双层对比,27,951 名 UKB 受试者;是"一次检查 = 多段/多帧"分层对齐的现成范式。
- **Unlocking the diagnostic potential of ECGs through information transfer from cardiac MRI (MMCL-ECG-CMR)** — Turgut et al. 2023, [arXiv:2308.05764](https://arxiv.org/abs/2308.05764) — 40,044 名 UKB,CMR→ECG 对比 + 掩码数据建模。
- **Whole Heart 3D+T Representation Learning Through Sparse 2D Cardiac MR Images** — Zhang et al., MICCAI 2024, [arXiv:2406.00329](https://arxiv.org/abs/2406.00329) — 把 SA + LA 切片当"稀疏二维切面"做掩码建模,14,000 名 UKB,对缺失切面稳健。
- **Supervised Contrastive Learning** — Khosla et al., NeurIPS 2020, [arXiv:2004.11362](https://arxiv.org/abs/2004.11362) — 多正样本 InfoNCE 的标准形式(SupCon),本方案损失直接可用。
- **Training Dense Retrievers with Multiple Positive Passages** — Wang et al., KDD 2026, [arXiv:2602.12727](https://arxiv.org/abs/2602.12727) — 系统比较 JointLH / SumMargLH / LSEPair 三种"多正样本"目标,指出随机只采一个正样本(Rand1LH)是很强的基线——**对本方案是重要警示:"随机采一正"可能已足够**。
- **M&M: Tackling False Positives in Mammography with a Multi-view and Multi-instance Learning Sparse Detector** — Truong Vu et al., MICCAI 2023, [arXiv:2308.06420](https://arxiv.org/abs/2308.06420) — 多视角跨注意力 + MIL 做乳腺级分类。
- **Towards Whole-Study Screening for Congenital Heart Disease in Fetal Ultrasound Using MIL** — Azzam et al. 2026, [arXiv:2609.31376](https://arxiv.org/abs/2609.31376) — "整次检查的多帧 → 一个案例级标签",MAE 预训练 + Transformer MIL。
- **Foundation Models Adaptation for Multi-View Multi-modal Cardiac MRI Segmentation and Direct EF Estimation** — [arXiv:2608.07291](https://arxiv.org/abs/2608.07291) — 在冻结的心脏 MRI 基础模型嵌入上做注意力 MIL 回归 LVEF(MAE 4.96、r=0.91),是"UKB 多切片 + 聚合"的近期实证。
- **Multiple Instance Learning via Iterative Self-Paced Supervised Contrastive Learning (ItS2CLR)** — CVPR 2023, [arXiv:2210.09452](https://arxiv.org/abs/2210.09452);**SC-MIL** — [arXiv:2303.13405](https://arxiv.org/abs/2303.13405) — bag/实例级监督对比在病理里的做法,但都不是跨模态。

## 是否已解决"一表多图"问题

**判定:部分解决。**

**已解决的部分(可直接复用,不构成新意)**
- "多张图 → 一个向量"的聚合机制成熟且被医学界广泛采用:ABMIL 的注意力池化、CLAM 的实例聚类约束、TransMIL 的 bag 内 Transformer、DSMIL 的双流聚合。
- 在同一设定(UKB 心脏 MRI 多切片 + 表格)上,ViTa 已给出"平均池化 + 行级对称 InfoNCE"的完整可行方案(42,000 受试者、6 SA + 3 LA、117 表格特征)。**任何新方案都必须先打败"先池化"这一基线,否则收益无法归因于多正样本损失。**

**解决了一半的部分(有收益,但换了模态)**
- MaMA 在乳腺 X 线上把"同一检查的多张视角图"显式当作同一段表格派生文本的多个正样本,并有明显收益(EMBED bACC 39.75 vs MM-MIL 35.11)。这证明"一表多图当多正样本"方向**不是空想**。
- 但它把多图问题转化为"多添一条 1:1 项",本质仍是行级 InfoNCE 的叠加,而不是对整组图的多正样本归一化;且表格必须先变成自然语言模板,失去了"结构化表格编码器"这一条路。

**未解决的部分(空白所在)**
- 把"一条表格记录 ↔ 其全部图像"写成**真正的多正样本 / bag 级对比目标**(SupCon 式全正样本同时入账、或 bag 级打分函数),并作为**预训练**目标,在"图 + 结构化表格"上验证——检索未见先例。
- UK Biobank / 心脏 MRI 多切片设定下,切片聚合方式的**系统消融**(mean / max / attention-MIL / 多正样本不聚合)未见发表。ViTa 用平均池化,但论文目的不是比较聚合策略。
- 假负样本率的**直接度量**:现有工作(含 TIP 本身)只报下游指标,没有报告"batch 内同记录冲突项占比"及其随 batch size 的变化。

**检索强度与局限(必须一起读)**
- 检索通道:arXiv API 摘要检索为主(多视角/多实例/心脏/表格/多正样本等 10 组查询),辅以 web_search。以下查询返回 **0 结果**:`abs:"multiple images per patient"`、`abs:"same patient" AND abs:"contrastive" AND abs:"tabular"`、`abs:"one patient" AND abs:"multiple images" AND abs:"contrastive"`;`abs:"multiple instance learning" AND (abs:"electronic health record" OR abs:"tabular")` 仅 3 条(最相关的 HyperAdAgFormer 还是有监督任务模型)。这支持"直接相关工作极薄"的判断。
- 局限:① 未做 Google Scholar / Semantic Scholar 全文与引文网络检索,arXiv 摘要检索**不能**排除"正文写了但摘要没提"的工作(尤其 MICCAI/MedIA 的聚合策略消融);② MEDFORM、HyperAdAgFormer、REVEAL++ 等只核实到摘要层面,方法细节按摘要保守表述,未读全文;③ 本报告未核实 TIP 官方代码中 UKB 切片→表格行的具体映射(即"一个受试者的切片是否确实各自成行"),该前提来自任务背景。
- 若要把"未解决"升级为"确定空白",还需补:MIDL/MICCAI 2024–2026 全文检索、Semantic Scholar 引文追踪(谁引用了 ViTa/MaMA 并改动了损失)。这一步本环境做不到(Scholar 系站点抓不到全文),需要人工或用机构数据库。

## 建议

**对"该空白值得做"的判断:支持,但必须重写立论。**

1. **不要写成"没人做过多正样本对比"**(MaMA、REVEAL++、SupCon 都在),要写成:**在"图 + 结构化表格"的 1:N 配对下,"先聚合再 1:1"与"不聚合的多正样本对比"从未被正面对比过**,而 TIP 的行级 ITC 恰好是"不聚合 + 1:1"这一最差组合——它既保留了假负样本,又没有利用多图的互补信息。
2. **主实验必须是"损失 × 聚合"的二维对照**,至少四格:① 切片级 1:1 InfoNCE(=TIP 现状);② 池化后 1:1 InfoNCE(=ViTa);③ 切片级 + 同记录多正样本(SupCon over bag,不池化);④ 注意力 MIL 池化 + bag 级对比。只报 ①→③ 的增益无法排除"只是加了聚合"。
3. **把假负样本率做成可测指标**,而不只是下游 AUC:统计 batch 内"图—表相似度矩阵"中同记录不同切片的冲突项占比,以及 batch size 从 64 到 1024 时该比例与增益的关系。这是本工作相对 ViTa/MEDFORM 最独特、最难被替代的贡献点(它们都直接池化,看不到这一层)。
4. **务必包含"随机采一个正样本"基线**。KDD 2026 的多正样本检索研究明确指出随机采单正(Rand1LH)是很强的基线;若不做这个对照,审稿人会用 MaMA 的"复制 1:1"来质疑"全正样本入账"的必要性。
5. **设计上要区分两种收益来源**:(a) 消除假负样本(损失层面),(b) 保留切片级细节(表示层面)。若只做 ②→③,收益只能归因于 (a);想把 (b) 也讲进去,就要保留切片级 token 并加 bag 级对齐(DSMIL/GECKO 的组合方式),否则池化已经把 (b) 抹掉了。
6. **诚实的风险陈述要写进 Related Work**:ViTa 已经在完全相同的公开数据(UKB)和相同的"图+表格"设定下做到了 42,000 人规模,新方案若只在 UKB 小规模子集上验证,新颖性会被数据规模压过。建议同时用 DVM-CAR(`*_all_views` 天然多视角)做第二个证据点——这与 Hager 2023 同时使用 UKB 和 DVM-CAR 的做法一致,也正好对上 TIP 自己的第二个数据集。
7. **待人决策的两件事(本环境无法核实)**:① TIP 官方实现里 UKB 的"切片 → 表格行"映射是否真为一图一行(若是"一人一行、切片在 batch 内展开"则假负样本的机理需要重新表述);② 是否需要把检索扩到 Google Scholar / Semantic Scholar 全文与引文网络,以把"未解决"从"arXiv 摘要层面未检出"升级为"可辩护的空白"。
