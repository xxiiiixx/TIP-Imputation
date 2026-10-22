# 角度 B：医学多视角/多切片 + 表格数据的表征学习

> 调研问题：在「多张图/多个切片 + 一份结构化表格」这个样本形态上，医学侧已经做到哪一步？聚合机制有哪些？哪些还没做？
> 背景：TIP（ECCV 2024，arXiv:2407.07582）的 ITC 是行级对称 InfoNCE，一条记录 ↔ 一张图；DVM-CAR 原始数据平均 5.87 图/广告，预处理去重后只用 1 张。要把样本改成 bag（1 条记录 = 1–4 图 + 1 表），必须知道「图像平均池化 + InfoNCE」之外的聚合机制与条件化机制已被谁做到什么程度。
> 核验方式：所有 arXiv 编号均通过 arXiv API（`export.arxiv.org/api/query`，`id_list` 或 `search_query`）返回的元数据核对题名/作者/年份/DOI；未能核到的写「未核实」。ViTa、MaMA 的部分方法细节引自本仓库前序全文核对记录 `docs/lit/b_multiview_medical.md`（已标注）。检索时间：2026-10-22。

## 一、结论摘要

1. **「多切片 → 单向量 → 与表格做行级对比」这条线已经做透。** ViTa（MedIA 2025，arXiv:2504.13037，42,000 名 UKB 受试者，6 短轴 + 3 长轴切片 + 117 项表格）的做法是**把切片 token 平均池化**，再与表格向量算对称 InfoNCE；MEDFORM（arXiv:2501.13277，肺癌 141,171 切片）用 MIL 聚合切片后做跨模态对比。二者都把「一表多图」的矛盾用**聚合消灭**，而不是用损失表达。单纯「平均池化 + InfoNCE」确实是已被占满的基线位。
2. **表格条件化切片聚合，只在有监督下游任务里出现过。** HyperAdAgFormer（ISBI 2026，arXiv:2601.21479）用超网络按病人表格生成聚合参数，是「表格决定多张切片怎么加权」的显式实现——但它是有监督分类/回归模型，不是预训练、不是对比学习。
3. **预训练里最接近「表格决定看哪张图」的是 EchoTab（arXiv:2610.13599）。** 它把每个临床测量值变成一个 token，让该 token **选择性注意与它相关的视角**，再用表格重建训练。方向对了（表格字段作为中间查询去选视角、且是自监督），但表格是**重建目标**而不是**条件输入**，且是超声心动图、单模态。
4. **共享-特有分解（shared-specific）从未被用到「图像 + 表格」这个异构对上。** 它成熟于多视图生成模型（VCCA-private / DVCCA，arXiv:1610.03454）、多模态情感（MISA，arXiv:2005.03545）、多视图信息瓶颈（arXiv:2002.07017、2204.12496、2507.02847）、分子 2D/3D（MVCIB，arXiv:2511.18404）、多模态脑影像（BrainFIBRE，arXiv:2607.00573）。图像+表格这边只有「两个编码器 + 共享潜空间」的隐式对齐（MMCL、TIP、ViTa），没有显式分解。
5. **「不是每个切片都含诊断信息」在切片层面已有成熟处理，但都在有监督/弱监督分类里**：ABMIL 的注意力池化、CLAM 的实例聚类、TransMIL 的 bag 内 Transformer、DSMIL 的双流；预训练侧的对应做法是 Pan-FM 的显著性引导掩码（arXiv:2605.07055），但它的「显著性」来自模型注意力，不是表格。
6. **⚠ 一处需要更正的背景描述**：任务背景写「MaMA（arXiv:2409.18119，多视角心脏 MRI + 表格）」。核验结果：**arXiv:2409.18119 是乳腺 X 线的多视角图文 CLIP（MaMA: Multi-View and Multi-Scale Alignment for CLIP in Mammography，IPMI 2025）**，不是心脏 MRI、也不吃结构化表格（它把表格模板化成报告文本）。检索未发现「心脏版 MaMA」，详见末节。
7. **对我们的净结论**：bag 化的三个可能新意点里，「多正样本 / bag 级对比」和「共享-特有分解」两处是真空；「表格条件化的切片门控」只在有监督侧出现过，预训练侧只有 EchoTab 一个近似点，且条件方向相反（目标 vs 条件）。这三点都需要与「平均池化 + InfoNCE」正面比较才有意义。

## 二、文献表

| 标题 | 会议/年份 | arXiv/DOI | 数据集与规模 | 图像聚合方式 | 是否用表格做条件 | 是否预训练 | 与我们的关系 |
|---|---|---|---|---|---|---|---|
| TIP: Tabular-Image Pre-training for Multimodal Classification with Incomplete Data | ECCV 2024 | arXiv:2407.07582 | DVM-CAR（176,414 行，1 图/行）+ 医学图-表 | 无（单图 1:1） | 部分（跨模态交互模块，摘要级） | 是（ITC+ITM+表格掩码重建） | 我们的基线；bag 化就是在它的样本粒度上改 |
| Towards Cardiac MRI Foundation Models (ViTa) | MedIA 2025 | arXiv:2504.13037 · DOI 10.1016/j.media.2025.103756 | UKB 42,000 人；6 短轴 + 3 长轴切片（每片 50 帧）+ 117 项表格 | **平均池化**（图像与表格嵌入各自平均后算对称 InfoNCE） | 否（表格只作对齐的另一端） | 是（多视角 MAE → 图-表对比 → 微调） | 设定重合度最高；「先聚合再 1:1」的最强基线，必须打败 |
| MEDFORM: A Foundation Model for Contrastive Learning of CT Imaging and Clinical Numeric Data | arXiv 2025（预印本） | arXiv:2501.13277 | 肺癌 141,171 切片 / 乳腺癌 8,100 / 结直肠 10,393 | MIL 聚合切片（具体聚合算子未在摘要说明） | 否 | 是（SimCLR 切片预训练 + 跨模态对比） | 「一条记录 ↔ 多张 CT 切片」最直接的预训练实例；仍是先聚合 |
| EchoTab: Measurement-Grounded Representations for Echocardiographic Diagnosis through Tabular Reconstruction | arXiv 2026（预印本） | arXiv:2610.13599 | 两个超声心动图数据集 | **测量 token 对视角的选择性注意力**（每个 token 自己挑相关 view） | 是（表格测量值即查询/重建目标） | 是（表格重建，无需负样本） | 与本方案最接近的预训练形态；但表格是目标不是条件 |
| Hypernetwork-Based Adaptive Aggregation for Multimodal MIL (HyperAdAgFormer) | ISBI 2026 | arXiv:2601.21479 | 冠脉钙化 CT 临床数据集（规模摘要未给） | **超网络按表格生成聚合参数**，聚合器为 transformer | **是（显式）** | 否（有监督 MIL） | 唯一「表格 → 切片权重」的直接证据；证明方向可行但非预训练 |
| Multi-View and Multi-Scale Alignment for CLIP in Mammography (MaMA) | IPMI 2025 (oral) | arXiv:2409.18119 | EMBED + RSNA-Mammo | 每步从同 study 再采一张视角图作正样本 + 同侧图像-图像对比（**不聚合**） | 否（表格先模板化为报告文本） | 是（图文对比） | 多正样本先例，但模态是图文、部位是乳腺；**不是心脏 MRI** |
| Best of Both Worlds: Multimodal Contrastive Learning with Tabular and Imaging Data (MMCL) | CVPR 2023 | arXiv:2303.14080 | UKB 40,000 人 + 120 临床特征；另在 DVM-CAR 验证 | 无（单切片 1:1） | 否 | 是（SimCLR + SCARF，LaaF） | TIP 的前身；「一表一行图」范式来源 |
| Advancing Stroke Risk Prediction Using a Multi-modal Foundation Model | NeurIPS 2024 AIM-FM workshop (oral) | arXiv:2411.09822 | UKB 结构脑 MRI + 临床数据 | 单 3D 体积输入（摘要未述切片选择） | 部分（image-tabular matching 模块） | 是（对比 + 匹配） | UKB 图-表预训练的另一支，验证「匹配项」的作用 |
| BrainFIBRE: A Foundation Model via Information Decomposition for Brain Microstructure | ECCV 2026 | arXiv:2607.00573 | UKB 55,592 人；NODDI 三张图（NDI/ODI/FWF） | 三图信息分解为 unique / synergistic / redundant，MoE 聚合 | 否（无表格） | 是（自监督 PID + 反事实候选构造） | **共享-特有分解在异构医学影像上的最新实现**，最接近「分解」思想 |
| Pan-FM: A Pan-Organ Foundation Model with Saliency-Guided Masking | arXiv 2026（预印本） | arXiv:2605.07055 | UKB 7 个器官 | 统一 backbone + **显著性引导掩码**（用注意力决定掩掉哪个器官） | 否 | 是（掩码自蒸馏） | 「注意力决定丢弃哪个视角」的预训练用法；条件来自注意力而非表格 |
| Attention-based Deep Multiple Instance Learning (ABMIL) | ICML 2018 | arXiv:1802.04712 | MIL 基准 + 两个病理数据集 | **注意力池化**（置换不变加权和） | 否 | 否 | 聚合的默认组件；mean/max 的对照 |
| Data Efficient and Weakly Supervised Computational Pathology (CLAM) | Nature BME 2021 | arXiv:2004.09666 | WSI（多队列） | 注意力 MIL + 实例级聚类约束 | 否 | 否（弱监督） | 「只有少数实例含诊断信息」的标准解法 |
| TransMIL: Transformer based Correlated MIL | NeurIPS 2021 | arXiv:2106.00908 | CAMELYON16 / TCGA-NSCLC / TCGA-RCC | **Transformer**（bag 内实例互相注意） | 否 | 否 | 切片间交互；若 bag 内切片有解剖顺序可用 |
| Dual-stream MIL with Self-supervised Contrastive Learning (DSMIL) | CVPR 2021 (oral) | arXiv:2011.08939 | WSI 两个数据集 | 双流 MIL（实例流 + bag 流，可训练距离度量） | 否 | 半（实例级自监督对比） | 「实例级保留 + bag 级聚合」的组合先例 |
| Using Multiple Instance Learning to Build Multimodal Representations | IPMI 2023 | arXiv:2212.05561 · DOI 10.1007/978-3-031-34048-2_35 | 医学图-文多任务 | 置换不变打分函数（bag 级） | 否 | 是（对比） | bag 级对比的理论依据：把多模态对齐写成对 bag 的打分 |
| Deep Variational Canonical Correlation Analysis（含 VCCA-private） | arXiv 2016（venue 未核实） | arXiv:1610.03454 | 多视图基准 | 不涉及（视图级） | 否 | 否（生成式） | 共享/私有变量分解的源头；表格可作「私有」那一侧 |
| MISA: Modality-Invariant and -Specific Representations | ACM MM 2020 (oral) | arXiv:2005.03545 | MOSI / MOSEI / UR-FUNNY | 不涉及 | 否 | 否 | 共享-特有分解的工程实现（相似度 + 正交 + 重构三损失） |
| Learning Robust Representations via Multi-View Information Bottleneck | arXiv 2020 | arXiv:2002.07017 | Sketchy / MIR-Flickr | 不涉及 | 否 | 是（无监督） | 多视图 IB：把「两视图不共享的信息」定义为冗余 |
| Self-Supervised Information Bottleneck for Deep Multi-View Subspace Clustering | IEEE TIP 2023 | arXiv:2204.12496 · DOI 10.1109/TIP.2023.3246802 | 多个多视图数据集 | 不涉及 | 否 | 是（自监督） | 共享潜空间 + 特有潜空间双分支的具体损失形式 |
| Pre-training GNNs on 2D and 3D Molecular Structures via Multi-View Conditional Information Bottleneck (MVCIB) | arXiv 2025（预印本） | arXiv:2511.18404 | 4 个分子领域 | 不涉及（视图 = 2D/3D 图） | **是（一个视图作另一视图的条件）** | 是 | 「跨视角条件 + 共享-特有」的最新形式，最接近可移植的配方 |
| MvHo-IB: Multi-View Higher-Order Information Bottleneck for Brain Disorder Diagnosis | MICCAI 2025 | arXiv:2507.02847 · DOI 10.1007/978-3-032-05182-0_40 | 三个 fMRI 数据集 | 不涉及（视图 = 脑网络） | 否 | 否 | 医学多视图 IB；说明 IB 已进入临床多视图，但没碰表格 |
| MedFuse: Multi-modal fusion with clinical time-series data and chest X-ray images | arXiv 2022 | arXiv:2207.07027 | MIMIC-IV + MIMIC-CXR | 不涉及（单图） | 否 | 否（有监督融合） | 临床时序 + 影像的融合基线；说明「异构临床数据 + 影像」主流仍是晚期融合 |

## 三、主题小节

### 3.1 「多切片 + 表格」的预训练主线：三代，三代都在聚合

- **第一代（2023，MMCL）**：SimCLR + SCARF，UKB 40,000 人、120 项临床特征、**每受试者一个心中部短轴切片**，1:1 配表。它确立了「图像编码器 + 表格编码器 + 对比」的骨架，并在 DVM-CAR 上验证过泛化。
- **第二代（2024，TIP）**：同一骨架 + 两阶段（先预训练再微调）+ 三个自监督任务（ITC / ITM / 表格掩码重建），重点是**表格不完整**。
- **第三代（2025–2026）**：ViTa 把切片数从 1 提到 9（6 短轴 + 3 长轴，每片 50 帧），并在对比前**把图像与表格嵌入各自平均池化**；MEDFORM 把切片数提到十万级，用 MIL 聚合；EchoTab 换掉了对比目标，改用「测量值 token + 表格重建」。

三代的共同点：**样本粒度始终是「一条记录 = 一个图像向量」**。多出来的图要么被池化、要么被 MIL 聚合，从没进入损失的正样本集合。这解释了为什么「平均池化 + InfoNCE」是必须打败的基线——它不是一个偷懒的实现，而是这条路线的标准解。

一个值得注意的细节：ViTa 的 Stage I batch size 只有 2、Stage II 才 256（前序全文核对记录），说明对比阶段的 batch 组织本身就是可调设计变量；bag 化之后 batch 内样本数会因 bag 大小而变，这个变量会更难控。

### 3.2 聚合机制谱系（回答「有哪些现成零件」）

| 机制 | 代表工作 | 关键性质 | 用在图-表预训练了吗 |
|---|---|---|---|
| mean pooling | ViTa | 置换不变、无参数、对切片数不敏感 | **是**（唯一一个） |
| max pooling | ABMIL 中的对照项 | 只保留最强实例，梯度稀疏 | 否 |
| attention pooling | ABMIL、CLAM、MEDFORM(MIL) | 权重可解释，能指出「哪张切片重要」 | 部分（MEDFORM 用了 MIL，但未说明算子） |
| Transformer（bag 内自注意） | TransMIL、DSMIL | 建模切片间关系，需位置/顺序编码 | 否 |
| 表格条件化聚合 | HyperAdAgFormer（超网络）、EchoTab（测量 token 作查询） | 聚合权重随表格变化 | **否（仅 EchoTab 在预训练里近似）** |
| 显著性引导丢弃 | Pan-FM | 用注意力决定掩掉哪个视角，防主导模态短路 | 否（条件来自注意力） |
| 不聚合（多正样本） | MaMA | 同一 anchor 的多个正样本同时入账 | 否（图文，非图-表） |

**空位很清楚**：mean / attention / transformer 都有人做过，但「表格条件化的聚合」在**预训练**里没有实例。

### 3.3 表格条件化的注意力与门控

三条不同的实现路径：

1. **超网络生成聚合参数（HyperAdAgFormer）**：表格 → 超网络 → 该病人的聚合权重/参数，直接改写 MIL 聚合器。论文的动机写得很直白：医生会**根据表格里的病情调整自己看切片的重点与判据**。这是「表格调制哪张切片重要」最干净的表述，但它服务于一个有监督任务，没有自监督信号，也没有跨模态对齐。
2. **测量值作查询（EchoTab）**：每个临床测量值（如 LVEF、室壁厚度）是一个 token，该 token 对视角做选择性注意力，训练目标是**从视角特征重建该测量值**。副产品是可解释的「测量—视角」对应关系，且作者报告学到的注意力与心内科公认的测量-视角关系一致。它不需要负样本、不需要大 batch——这两点对我们很有吸引力（DVM-CAR 的 batch 组织本来就受 bag 大小影响）。
3. **条件信息瓶颈（MVCIB）**：一个视图作为另一个视图的条件，在共享信息最大化的同时压掉各视图的特有噪声。配方可移植，但用在分子图上，且两个视图同构（都是图）。

**判断**：把「表格字段」作为**条件**去调制「哪张图/哪个切片更重要」，在**预训练**里没有先例；最接近的 EchoTab 条件方向相反（表格是重建目标），HyperAdAgFormer 方向正确但有监督。这是一个比「多正样本」更窄、也更容易讲清楚的新意点，但必须回答一个问题：**条件化聚合带来的增益，是否只是「更好的聚合器」的增益？** 消融上需要「同样参数量、但条件输入被 shuffle」的对照。

### 3.4 共享-特有分解：成熟但没碰过「图像 + 表格」

这条线的技术演进：

- **源头**：VCCA-private / DVCCA（arXiv:1610.03454）把潜变量分成「两视图共有的 common variables」与「各自私有的 private variables」，用变分下界无监督学出来。
- **多视图 IB**：MIB（arXiv:2002.07017）把「两视图不共享的信息」定义为冗余并压掉；SIB-MSC（arXiv:2204.12496）给出「共享潜空间 + 特有潜空间」双分支的具体损失；MvHo-IB（arXiv:2507.02847）把它带到 fMRI 诊断。
- **多模态工程化**：MISA（arXiv:2005.03545）用相似度损失 + 正交损失 + 重构损失三件套做模态不变/模态特有分解，是这条线最常被借用的实现。
- **异构医学模态**：BrainFIBRE（arXiv:2607.00573）用偏信息分解把三张 NODDI 图分成 unique / synergistic / redundant，并在 55,592 名 UKB 受试者上自监督预训练——**这是「分解」在真实异构医学影像上最大规模的一次落地**。
- **跨视角条件**：MVCIB（arXiv:2511.18404）把条件 IB 与子结构锚点结合，做 2D/3D 双视图预训练。

**图像 + 表格这个异构对上的现状**：MMCL / TIP / ViTa 都只有一个共享潜空间（对比损失隐式对齐），没有任何工作把「表格里与图像无关的字段」（价格、里程、用药史）显式分离成 private 表示。而在 DVM-CAR 上这一点尤其突出——广告表格里的价格、里程、注册年份与图像内容基本无关，却被迫挤进同一个对齐空间。**这是本方案最干净的一个可讲点**，但代价是引入分解损失（相似度/正交/重构）后超参会变多。

### 3.5 「不是每个切片都含诊断信息」的三种处理

1. **学权重**：ABMIL 的注意力池化给每个实例一个贡献分；CLAM 再加实例级聚类约束，让模型在大 bag 里也能收敛；TransMIL 用 bag 内 Transformer 建模切片间关系。这一支默认「bag 里必然有噪声实例」，用数据驱动的方式压掉。
2. **学丢弃**：Pan-FM 发现多器官预训练会出现「主导器官短路」（模型过度依赖脂肪/心脏），于是用模型自身的注意力分布去**掩掉主导器官**。这是把「选择」写进预训练目标的一个直接例子——只是选择依据不是表格。
3. **学对应**：EchoTab 让每个测量值自己去找相关视角，等价于把「哪张图重要」拆成「对哪个测量重要」。这比单一注意力权重信息量更大，也更适合我们的场景（表格有多个字段，不同字段关心的图不同）。

**对我们的含义**：如果 bag 里 1–4 张图只有部分含诊断信息，那么「一个 bag 一个权重向量」可能不够，需要「每个表格字段一个权重向量」。这正好是 EchoTab 的形式，也是 HyperAdAgFormer 的超网络形式；两者都没在「图像 + 表格 + 对比预训练」里出现过。

## 四、三个问题的回答

### 问题 1：这些工作里图像聚合用什么？

逐条列（只列实际读到的）：

| 工作 | 聚合方式 | 依据 |
|---|---|---|
| ViTa | **mean pooling**（图像与表格嵌入各自平均后做对称 InfoNCE） | 前序全文核对记录（引原文 "we apply average pooling to both imaging and tabular embeddings"） |
| MEDFORM | **MIL 聚合**（算子未在摘要说明，需读全文确认是 attention 还是 mean） | 摘要原文 "processes CT slice through multiple instance learning (MIL)" |
| EchoTab | **测量 token 的选择性注意力**（每个测量一个 query，对视角做注意力） | 摘要原文 "Each measurement token selectively attends to the views relevant to its estimation" |
| HyperAdAgFormer | **表格条件化的 transformer 聚合**（超网络按表格改聚合参数） | 摘要原文 "adaptively modifies the feature aggregation strategy for each patient based on tabular data through a hypernetwork" |
| MaMA | **不聚合**：从同 study 再采一张视角图作正样本，两张图各自算对称图文 InfoNCE，另加同 study 图像-图像对比 | 前序全文核对记录（§3.2 原文） |
| TIP / MMCL | **无聚合**（单图 1:1） | 摘要 + 数据流水线 |
| BrainFIBRE | **信息分解 + MoE**（三张图分成 unique/synergistic/redundant 后由专家混合聚合） | 摘要 |
| Pan-FM | **统一 backbone + 显著性引导掩码**（不聚合，改丢弃） | 摘要 |
| ABMIL / CLAM | **attention pooling**（CLAM 另加实例聚类约束） | 摘要 |
| TransMIL | **Transformer**（bag 内自注意） | 摘要 |
| DSMIL | **双流 MIL**（实例流 + bag 流 + 可训练距离度量） | 摘要 |
| 2411.09822（卒中风险） | **单 3D 体积**（无切片级聚合） | 摘要（未述切片选择） |

一句话：**mean / attention / transformer / 不聚合 四种都有先例；表格条件化聚合只有 HyperAdAgFormer（有监督）与 EchoTab（预训练，但表格是目标）两个点。**

### 问题 2：有没有把表格字段作为条件去调制「哪张图/哪个切片更重要」的**预训练**？

**没有找到严格满足的。** 分三档说清楚：

- **方向正确 + 是预训练**：**EchoTab（arXiv:2610.13599）**。它让表格里的每个测量值成为一个查询 token，去选择与它相关的视角，用表格重建做自监督。但它把表格当**重建目标**，不是**条件输入**；也就是说它回答的是「这张图能不能预测这个测量值」，不是「给定这份表格，哪张图更该被看」。且它是超声心动图单模态、两个私有数据集，没有跨模态对齐损失。
- **方向正确 + 有监督**：**HyperAdAgFormer（arXiv:2601.21479，ISBI 2026）**。表格经超网络直接改写切片聚合参数，动机与我们的设想几乎一字不差（医生按表格调整看切片的重点）。但它是下游有监督 MIL，没有预训练、没有对比、没有跨样本负样本。
- **方向不对但机制可借**：**Pan-FM（arXiv:2605.07055）** 用注意力分布决定掩掉哪个视角——「选择」进了预训练目标，但条件来自模型自身注意力而非表格；**TIP 的跨模态交互模块**（摘要级，未核细节）让表格与图像特征交互，但发生在池化后的全局特征上，不参与「选哪张图」。

**结论**：这是一个真实的空白，但窄。写作时必须区分三种近似物：条件方向（目标 vs 条件）、监督形式（预训练 vs 有监督）、条件粒度（整份表格 vs 单个字段）。我们如果做「表格字段 → 切片权重」的预训练，最近的邻居是 EchoTab，必须明确说出「我们把它从重建目标改成条件、并加上跨模态对比」这一差别。

### 问题 3：共享-特有分解有没有被用到「图像 + 表格」这种异构模态上？

**没有。** 检索到的所有共享-特有工作都落在同构或近同构视图上：

- 多视图生成（DVCCA / VCCA-private）：两个视图都是特征向量；
- 多模态情感（MISA）：文本 / 音频 / 视频，三个序列；
- 多视图 IB（MIB、SIB-MSC、MvHo-IB）：同一对象的不同特征子集或脑网络；
- 分子（MVCIB）：2D 图与 3D 几何；
- 多模态影像（BrainFIBRE）：同一受试者的三张定量 MRI 图。

**最接近的三个**，按接近程度排：

1. **BrainFIBRE**——异构医学模态 + 显式信息分解（unique / synergistic / redundant）+ 自监督预训练 + UKB 规模。它的「unique」正是我们想要的「表格私有信息」位置，只是它的三路输入全是图像。
2. **MVCIB**——跨视角条件 IB：一个视图作另一视图的条件，同时做共享-特有分离。配方可直接搬到「表格作条件、图像作被条件化的那一侧」，但原文是分子图。
3. **MMCL / TIP / ViTa 的共享潜空间**——只有「共享」，没有「特有」。它们事实上把表格的全部信息都压进对齐空间，包括与图像无关的字段。这不是分解，但是分解要超越的基线。

**判断**：这是三个空白里最「干净」的一个（没人做过、动机清楚、有现成损失可搬），但也是风险最高的一个：分解损失（相似度 + 正交 + 重构）在 TIP 已有的 ITC/ITM/MTM 之上再加三项，超参与训练稳定性都更难，而且「表格私有信息」在 DVM-CAR 上是否真的有语义（价格、里程）需要先做小规模验证——如果私有子空间学出来是噪声，这条线就白做。

## 五、未核实 / 查不到

| 条目 | 状态 | 说明 |
|---|---|---|
| MaMA「多视角心脏 MRI + 表格」 | **描述与编号不符** | arXiv:2409.18119 实为乳腺 X 线多视角图文 CLIP（IPMI 2025）。Europe PMC 检索 `TITLE:"MaMA"` 与 arXiv 检索 `all:"multi-view" AND all:"tabular" AND all:"cardiac"`（仅命中 EchoTab）均未见心脏版 MaMA。若确有此工作，编号需重新核对。 |
| DVCCA / VCCA-private 的正式发表 venue | 未核实 | 仅有 arXiv:1610.03454（2016）。常被引作 ICLR 2017 workshop，但本次未核到正式出处。 |
| ViTa 的「117 项表格特征」与平均池化原文措辞 | 引自前序记录 | 来自 `docs/lit/b_multiview_medical.md` 的全文核对，本次未重读 ViTa 全文；arXiv 摘要只确认「42,000 名 UKB 受试者、3D+T 短轴与长轴 cine stacks、与表格融合」。 |
| TIP 的 multimodal interaction module 是否以表格为 query | 未核实（摘要级） | 摘要只说有「multimodal interaction module for inter-modality representation learning」，具体注意力方向需读全文。 |
| MEDFORM 的 MIL 聚合算子（attention / mean） | 未核实 | 摘要只写 "through MIL"。 |
| HyperAdAgFormer 的数据集规模与表格字段数 | 未核实 | 摘要未给数字，仅称 "the clinical dataset"。 |
| 2411.09822 是否做切片选择或 3D 分块 | 未核实（摘要级） | 摘要只说结构脑 MRI + 临床数据 + 对比/匹配。 |
| 「关键切片选择」（key slice selection）专题 | **检索未完成** | arXiv API 在本次检索后半段持续返回 `unsupported content type`（疑限流），未能跑完 `slice selection` / `key slice` 系列查询；Europe PMC 补查 `TITLE_ABS:"key slice" AND TITLE_ABS:"cardiac"` 命中 **0 条**。因此「关键切片选择在心脏 MRI 上是否有专门工作」这一条只做到「未找到」，不是「确认不存在」。 |
| FiLM 式表格门控（表格 → 特征调制）在医学图-表预训练中的实例 | 未找到 | 未做系统检索（同上，arXiv 受限）；当前只核到 HyperAdAgFormer 的超网络形式与 EchoTab 的查询形式。 |
| 2026 年的四条（2601.21479 / 2605.07055 / 2607.00573 / 2610.13599） | 已核验存在 | 均通过 arXiv API 返回的元数据核对（题名、作者、日期、venue 注释）；但均为预印本或刚接收，尚无同行评审后的版本可对照。 |
