# 参考文献总表（合并去重）

> **合并来源（8 个文件）**：`docs/lit/a_false_negatives.md`、`docs/lit/b_multiview_medical.md`、`docs/lit/c_image_tabular.md`、`docs/lit2/a_mil_bag.md`、`docs/lit2/b_medical_bag.md`、`docs/lit2/c_ecommerce_bag.md`、`docs/lit2/d_set_contrastive.md`、`docs/lit2/e_novelty_check.md`
>
> **这 8 个源文件已合并后删除**（原文见 git 历史），本表是唯一有效的文献清单；下文"核不上"节的"来源"列保留原路径作为出处记录。
>
> **收录范围说明**：除各源文件的主表条目外，也收了少量"原文标为已核验、但未列入其正文主表"的条目（约 17 条，均有可核编号）。若只需主表条目，按"来源"列筛选即可。
>
> **收录口径**：只收原文件标为已核验的条目。原文件标「未核实 / 核不上 / 待核实 / 仅检索命中未读摘要」的，一律不进本表，集中列在文末「核不上的条目（勿引用）」。
>
> **去重口径**：同一 arXiv ID 或同一 DOI 只出现一次。同一工作在不同文件分别给出 arXiv 号与 DOI（各记一半）时合并为一行、两个编号并列。描述有冲突时以更具体、更晚核验的那份为准，另一个说法用 `<!-- 冲突: ... -->` 紧跟在该行后记录。
>
> **统计**：收录 **118** 条 · 去重掉 **54** 条重复出现（8 个文件共给出 173 条候选，其中 1 条 CFCML 因未读摘要转入「核不上」，进入合并的 172 条合并为 118 条唯一文献）· 核不上 **21** 条 · 共 **8** 节
>
> **编号修正（已按正确编号收录）**：TransMIL = `arXiv:2106.00908`（非 2102.04824）；BiCro = `arXiv:2303.12419`（非 2303.12458）；DenseCL 所记 `2103.15923` 实为量子物理论文，未收录，见文末。
>
> 最后一列取值：`机制先例` / `撞车风险` / `基线` / `理论依据` / `数据来源` / `背景`。

---

## 一、理论依据：置换不变、多模态增益与共享-特有分解

| ID | 标题 | 会议/期刊 年份 | arXiv 或 DOI | 一句话做了什么 | 在我们的论证里充当什么 |
|---|---|---|---|---|---|
| deepsets-zaheer2017 | Deep Sets | NeurIPS 2017 | arXiv:1703.06114 | 证明置换不变函数必为 `ρ(Σφ(x))` 形式，mean/sum/max 都是其特例，给出 set encoder 骨架 | 理论依据 |
| settransformer-lee2018 | Set Transformer | arXiv 2018（会议版本未核实） | arXiv:1810.00825 | 用 attention 建模集合内元素交互，inducing points 把复杂度降到线性 | 理论依据 |
| multimodal-provably-2021 | What Makes Multi-modal Learning Better than Single (Provably) | NeurIPS 2021 | arXiv:2106.04538 | 证明共享隐空间的估计更准、总体风险更小；结论是多模态优于任一子集，**并未说集合越大越好** | 理论依据 |
| dvcca-wang2016 | Deep Variational Canonical Correlation Analysis（含 VCCA-private） | arXiv 2016（会议版本未核实） | arXiv:1610.03454 | 把隐变量分解为跨视图 shared latent 与每视图 private latent，用变分下界无监督学出 | 理论依据 |
| misa-hazarika2020 | MISA: Modality-Invariant and -Specific Representations for Multimodal Sentiment Analysis | ACM MM 2020 (Oral) | arXiv:2005.03545 | modality-invariant / modality-specific 双子空间，配相似度、正交、重构三损失，是共享-特有分解最常被借用的实现 | 理论依据 |
| mib-federici2020 | Learning Robust Representations via Multi-View Information Bottleneck | arXiv 2020 | arXiv:2002.07017 | 把「两视图不共享的信息」定义为冗余并压掉 | 理论依据 |
| sibmsc-2023 | Self-Supervised Information Bottleneck for Deep Multi-View Subspace Clustering | IEEE TIP 2023 | arXiv:2204.12496 · DOI 10.1109/TIP.2023.3246802 | 给出共享潜空间 + 特有潜空间双分支的具体损失形式 | 理论依据 |
| mvhoib-2025 | MvHo-IB: Multi-View Higher-Order Information Bottleneck for Brain Disorder Diagnosis | MICCAI 2025 | arXiv:2507.02847 · DOI 10.1007/978-3-032-05182-0_40 | 把多视图信息瓶颈带进 fMRI 临床多视图诊断，但没碰表格 | 理论依据 |
| mvcib-2025 | Pre-training GNNs on 2D and 3D Molecular Structures via Multi-View Conditional Information Bottleneck (MVCIB) | arXiv 2025 | arXiv:2511.18404 | 一个视图作另一视图的条件，同时做共享-特有分离，是「跨视角条件 + 共享-特有」最接近可移植的配方 | 理论依据 |
| film-perez2018 | FiLM: Visual Reasoning with a General Conditioning Layer | AAAI 2018 | arXiv:1709.07871 · DOI 10.1609/aaai.v32i1.11671 | 用条件向量生成 feature-wise 仿射调制 γ/β，是把「表格当条件」落到聚合算子上的最简实现 | 机制先例 |

## 二、多示例与集合聚合：bag 内权重、交互、选择与条件化

| ID | 标题 | 会议/期刊 年份 | arXiv 或 DOI | 一句话做了什么 | 在我们的论证里充当什么 |
|---|---|---|---|---|---|
| abmil-ilse2018 | Attention-based Deep Multiple Instance Learning | ICML 2018 | arXiv:1802.04712 | 把 MIL 写成 bag 标签的 Bernoulli 似然，提出置换不变的 attention 聚合，权重可读、可解释 | 基线 |
| clam-lu2021 | Data Efficient and Weakly Supervised Computational Pathology on Whole Slide Images (CLAM) | Nature Biomedical Engineering 2021 | arXiv:2004.09666 · DOI 10.1038/s41551-020-00682-w | 注意力 MIL 上再加实例级聚类约束，只用 slide 级标签训练，说明一个 bag 可完全靠 bag 标签驱动 | 机制先例 |
| transmil-shao2021 | TransMIL: Transformer based Correlated Multiple Instance Learning for Whole Slide Image Classification | NeurIPS 2021 | arXiv:2106.00908 | 指出注意力 MIL 丢掉实例间相关性，用 Transformer + PPEG 显式建模 bag 内实例关系（CAMELYON16 AUC 93.09%） | 机制先例 <!-- 冲突: 早期记作 arXiv:2102.04824，经核验正确编号为 2106.00908，已按后者收录 --> |
| dsmil-li2021 | Dual-stream Multiple Instance Learning Network with Self-supervised Contrastive Learning (DSMIL) | CVPR 2021 (oral) | arXiv:2011.08939 · DOI 10.1109/cvpr46437.2021.01409 | 双流 MIL（实例流取 max + 关键实例引导的 bag 流）+ 实例级自监督对比预训练，与全监督差距 <2% | 机制先例 |
| gecko-kapse2025 | GECKO: Gigapixel Vision-Concept Contrastive Pretraining in Histopathology | arXiv 2025 | arXiv:2504.01009 | 双分支 MIL：一支把 patch 聚合成 WSI 级嵌入，一支把概念相似度聚合成 WSI 级概念嵌入，两者做 bag 级对比 | 机制先例 |
| milsurvey-carbonneau2018 | Multiple instance learning: A survey of problem characteristics and applications | Pattern Recognition 2018 | DOI 10.1016/j.patcog.2017.10.009 | MIL 假设的分类学（standard/collective 等）与算法应用综述，给出 standard assumption 与 witness rate 的标准语言 | 理论依据 |
| milbenchmarks-2021 | mil-benchmarks: Standardized Evaluation of Deep Multiple-Instance Learning Techniques | arXiv 2021 | arXiv:2105.01443 | 把多种 deep MIL 放到统一的预处理与评测协议下比较 | 基线 |
| fivepool-icassp2019 | A Comparison of Five Multiple Instance Learning Pooling Functions for Sound Event Detection with Weak Labeling | ICASSP 2019 | DOI 10.1109/icassp.2019.8682847 | 在弱标签声音事件检测上横向比较五种 MIL pooling | 基线 |
| miles-chen2006 | MILES: Multiple-Instance Learning via Embedded Instance Selection | IEEE TPAMI 2006 | DOI 10.1109/tpami.2006.248 | 用「嵌入实例选择」把 bag 表示成与原型集的相似度向量，是原型类方法的源头 | 机制先例 |
| dtfdmil-zhang2022 | DTFD-MIL: Double-Tier Feature Distillation Multiple Instance Learning | CVPR 2022 | DOI 10.1109/cvpr52688.2022.01824 | 把大 bag 拆成伪 bag 做双层特征蒸馏 | 机制先例 |
| hmil-2024 | HMIL: Hierarchical Multi-Instance Learning | IEEE TMI 2024 | DOI 10.1109/tmi.2024.3520602 | 层次化多实例学习做细粒度 WSI 分类，给出「实例→bag→更高层」的层次先例 | 机制先例 |
| its2clr-2023 | Multiple Instance Learning via Iterative Self-Paced Supervised Contrastive Learning (ItS2CLR) | CVPR 2023 | arXiv:2210.09452 · DOI 10.1109/cvpr52729.2023.00327 | 无实例标签时迭代自步生成实例伪标签并做监督对比 | 机制先例 <!-- 合并: lit/b 给 arXiv:2210.09452、lit2/a 给 CVPR 2023 DOI，为同一工作，合并为一行 --> |
| scmil-2024 | SC-MIL: Supervised Contrastive MIL for Imbalanced Classification in Pathology | WACV 2024 | arXiv:2303.13405 · DOI 10.1109/wacv57701.2024.00776 | 监督对比 + MIL，专门处理病理分类的类不平衡 | 机制先例 <!-- 合并: lit/b 给 arXiv:2303.13405、lit2/a 给 WACV 2024 DOI，为同一工作，合并为一行 --> |
| rethinkingmil-2024 | Rethinking MIL for WSI Classification: A Good Instance Classifier Is All You Need | IEEE TCSVT 2024 | DOI 10.1109/tcsvt.2024.3400876 | 主张力气应放在实例分类器（用对比或自监督预训练），聚合结构其次 | 基线 |
| contrastivemil-cancers2022 | Contrastive Multiple Instance Learning: An Unsupervised Framework for Learning Slide-Level Representations | Cancers 2022 | DOI 10.3390/cancers14235778 | 完全无标签，用 bag 级对比学切片级表示，是无标签 bag 级对比的干净先例 | 机制先例 |
| cmil-reid-2024 | Contrastive Multiple Instance Learning for Weakly Supervised Person ReID | arXiv 2024 | arXiv:2402.07685 | 弱监督 ReID 中用对比 MIL，bag = 同一身份的多张检测框，形态上与「一条记录多张图」最接近 | 机制先例 |
| pcl-li2020 | Prototypical Contrastive Learning of Unsupervised Representations (PCL) | arXiv 2020 | arXiv:2005.04966 | 用聚类中心（原型）当对比锚点，替代纯实例对 | 基线 |
| lnplmil-2023 | LNPL-MIL: Learning from Noisy Pseudo Labels | ICCV 2023 | DOI 10.1109/iccv51070.2023.01965 | 用带噪伪标签提升 MIL 的实例级学习 | 机制先例 |
| symmetrymil-2025 | Multiple instance learning with noisy labels based on symmetry loss | Applied Soft Computing 2025 | DOI 10.1016/j.asoc.2025.112795 | 用对称损失抵抗 MIL 的标签噪声，属重加权一族 | 机制先例 |
| keyinstance-icpr2021 | Sparse Network Inversion for Key Instance Detection in MIL | ICPR 2021 | DOI 10.1109/icpr48806.2021.9413230 | 通过稀疏网络反演定位 bag 中的关键实例，提供「哪张图是关键」的可评估指标 | 机制先例 |
| milmultimodal-wang2023 | Using Multiple Instance Learning to Build Multimodal Representations | IPMI 2023 | arXiv:2212.05561 · DOI 10.1007/978-3-031-34048-2_35 | 把图文多模态表征学习正式接入 MIL，给出置换不变打分函数的一般形式并派生新对比目标 | 理论依据 |
| mcat-chen2021 | Multimodal Co-Attention Transformer for Survival Prediction in Gigapixel WSIs (MCAT) | ICCV 2021 | DOI 10.1109/iccv48922.2021.00398 | 基因组学特征当 query，对 WSI patch 集做 dense co-attention 聚合，可解释并降低 bag 空间复杂度 | 机制先例 |
| mcatot-2023 | MCAT-OT: Optimal Transport based co-attention for WSI survival prediction | ICCV 2023 | DOI 10.1109/iccv51070.2023.01942 | 把 MCAT 的 co-attention 换成最优传输并加全局结构一致性，这条条件聚合线在被持续改进 | 机制先例 |
| attrmih-tmm2022 | Attribute-Guided Multiple Instance Hashing | IEEE TMM 2022 | DOI 10.1109/tmm.2022.3190222 | 用属性引导多示例哈希做跨模态零样本检索；此处的「属性」是类语义属性，不是一条记录的字段 | 背景 |
| attrimil-2025 | AttriMIL: attention from instance attributes for MIL | Medical Image Analysis 2025 | DOI 10.1016/j.media.2025.103631 | 从实例自身属性视角重构注意力权重；是「实例属性」而非「外部表格条件」，容易被误引 | 背景 |
| miml-zhou2011 | Multi-instance multi-label learning (MIML) | Artificial Intelligence 2011 | DOI 10.1016/j.artint.2011.10.002 | 一条 bag 对应多个标签，与「一条记录多个字段各自可能对应不同图」结构相似，但未用于对比预训练 | 理论依据 |
| hcsc-2022 | HCSC: Hierarchical Contrastive Selective Coding | CVPR 2022 | DOI 10.1109/cvpr52688.2022.00948 | 在「图像内区域→图像→类原型」三级做对比，给「图→bag→记录」三层对比提供结构 | 机制先例 |

## 三、医学多视角/多切片 + 表格

| ID | 标题 | 会议/期刊 年份 | arXiv 或 DOI | 一句话做了什么 | 在我们的论证里充当什么 |
|---|---|---|---|---|---|
| vita-zhang2025 | Towards Cardiac MRI Foundation Models: Comprehensive Visual-Tabular Representations for Whole-Heart Assessment and Beyond (ViTa) | Medical Image Analysis 2025 | arXiv:2504.13037 · DOI 10.1016/j.media.2025.103756 | 42,000 名 UKB 受试者、6 短轴 + 3 长轴切片（每片 50 帧）+ 117 项表格；把图像与表格嵌入**各自平均池化**后算对称 InfoNCE | 基线 |
| medform-jung2025 | MEDFORM: A Foundation Model for Contrastive Learning of CT Imaging and Clinical Numeric Data in Multi-Cancer Analysis | arXiv 2025 | arXiv:2501.13277 | 先用 SimCLR 训切片特征提取器，再用 MIL 聚合切片做 CT 与临床数值的跨模态对比（肺癌 141,171 切片） | 基线 |
| hyperadagformer-shiku2026 | Hypernetwork-Based Adaptive Aggregation for Multimodal Multiple-Instance Learning in Predicting Coronary Calcium Debulking (HyperAdAgFormer) | IEEE ISBI 2026 | arXiv:2601.21479 | 用超网络按该病人的表格数据自适应调制其 CT 切片的聚合参数；有监督 MIL 任务模型，非预训练、非对比、无多正样本 | 撞车风险 <!-- 冲突: 早期被写成「广告多图 + 表格」场景；核验后为冠脉钙化 CT 病人级多切片 MIL、有监督非对比。以后者为准 --> |
| mama-du2025 | MaMA: Multi-View and Multi-Scale Alignment for Contrastive Language-Image Pre-training in Mammography | IPMI 2025 (oral) | arXiv:2409.18119 | 从同一 study 均匀采另一张视角图作正样本、对两图同时算对称图文 InfoNCE，再加同 study 图像—图像对比；报告模板由表格数据自动生成。EMBED BI-RADS 线性探测 bACC 39.75 / AUC 77.50，优于 MM-MIL 35.11 / 76.12 | 撞车风险 <!-- 冲突: 任务背景曾写成「多视角心脏 MRI + 表格」；核验后为乳腺 X 线多视角图文 CLIP，表格须先模板化为报告。以后者为准 --> |
| revealpp-meidinger2026 | REVEAL++: Differentiable Phenotypic Grouping for Vision-Language Retinal Modeling of Alzheimer's Disease Risk | MICCAI 2026 | arXiv:2606.19522 | UKB 视网膜图 + 临床风险档案，把「风险档案相似的个体」当多正样本对；从离散硬分组改为可微连续相似度的软多正样本对比 | 机制先例 |
| echotab-2026 | EchoTab: Measurement-Grounded Representations for Echocardiographic Diagnosis through Tabular Reconstruction | arXiv 2026 | arXiv:2610.13599 | 每个临床测量值是一个 token，该 token 对视角做选择性注意力，训练目标是从视角特征重建该测量值；表格是重建目标而非条件输入 | 撞车风险 |
| tactic-2026 | Whole-Body MRI Classification via Prompt-Based Clinical Conditioning (TACTIC) | arXiv 2026 | arXiv:2608.30824 | 把临床表格属性编码成 prompt 注入视觉主干做条件化视觉特征学习，支持任意数量表格输入、免插补；有监督、单检查 | 撞车风险 |
| hyperfusion-2025 | Hyperfusion: hypernetwork-based imaging-tabular fusion | Medical Image Analysis 2025 | DOI 10.1016/j.media.2025.103503 | 超网络把表格特征映射为影像网络的调制参数做融合；有监督、单影像、无 bag 与对比目标 | 机制先例 |
| brainfibre-2026 | BrainFIBRE: A Foundation Model via Information Decomposition for Brain Microstructure | ECCV 2026 | arXiv:2607.00573 | UKB 55,592 人，三张 NODDI 图分解为 unique / synergistic / redundant 后由 MoE 聚合，自监督预训练 | 机制先例 |
| panfm-2026 | Pan-FM: A Pan-Organ Foundation Model with Saliency-Guided Masking | arXiv 2026 | arXiv:2605.07055 | 统一 backbone + 显著性引导掩码，用模型自身注意力决定掩掉哪个器官，防主导模态短路 | 机制先例 |
| ptacl-selivanov2025 | PTACL: Global and Local Contrastive Learning for Joint Representations from Cardiac MRI and ECG | MICCAI 2025 | arXiv:2506.20683 | 病人级（global）+ 时序级（local）双层对比，27,951 名 UKB 受试者，是「一次检查 = 多段/多帧」分层对齐的现成范式 | 机制先例 |
| mmclecg-turgut2023 | Unlocking the diagnostic potential of ECGs through information transfer from cardiac MRI (MMCL-ECG-CMR) | arXiv 2023 | arXiv:2308.05764 | 40,044 名 UKB，CMR→ECG 对比 + 掩码数据建模 | 背景 |
| wholeheart-zhang2024 | Whole Heart 3D+T Representation Learning Through Sparse 2D Cardiac MR Images | MICCAI 2024 | arXiv:2406.00329 | 把 SA + LA 切片当稀疏二维切面做掩码建模，14,000 名 UKB，对缺失切面稳健 | 背景 |
| mm-mammo-vu2023 | M&M: Tackling False Positives in Mammography with a Multi-view and Multi-instance Learning Sparse Detector | MICCAI 2023 | arXiv:2308.06420 | 多视角跨注意力 + MIL 做乳腺级分类 | 机制先例 |
| fetalchd-azzam2026 | Towards Whole-Study Screening for Congenital Heart Disease in Fetal Ultrasound Using MIL | arXiv 2026 | arXiv:2609.31376 | 「整次检查的多帧 → 一个案例级标签」，MAE 预训练 + Transformer MIL | 背景 |
| cardiacseg-2026 | Foundation Models Adaptation for Multi-View Multi-modal Cardiac MRI Segmentation and Direct EF Estimation | arXiv 2026 | arXiv:2608.07291 | 在冻结的心脏 MRI 基础模型嵌入上做注意力 MIL 回归 LVEF（MAE 4.96、r=0.91） | 背景 |
| stroke-ssl-delgrange2024 | Advancing Stroke Risk Prediction Using a Multi-modal Foundation Model (A Self-Supervised Model for Multi-modal Stroke Risk Prediction) | NeurIPS 2024 AIM-FM Workshop | arXiv:2411.09822 | UKB 结构脑 MRI + 临床表格自监督预训练，对比 + image-tabular matching，多模态融合优于单模态 | 背景 |
| medfuse-hayatshirazi2022 | MedFuse: Multi-modal fusion with clinical time-series data and chest X-ray images | arXiv 2022 | arXiv:2207.07027 | MIMIC-IV + MIMIC-CXR 的有监督晚期融合基线，说明异构临床数据 + 影像主流仍是晚期融合 | 背景 |
| healnet-hemker2024 | HEALNet: Multimodal Fusion for Heterogeneous Biomedical Data | NeurIPS 2024 | arXiv:2311.09115 | WSI（万级 patch）+ 多组学 + 表格，迭代跨模态注意力，原生支持模态缺失（TCGA） | 机制先例 |
| cardium-vega2025 | CARDIUM: A Multimodal Dataset for Fetal Ultrasound and Cardiac Analysis | ICCV 2025 Workshop (CVAMD) | arXiv:2510.15208 · DOI 10.1109/ICCVW69036.2025.00129 | 胎儿超声/心超 + 产妇临床记录，cross-attention 融合；配对仍按患者聚合 | 数据来源 |
| alz-tabularattention-2023 | Multimodal Contrastive Learning and Tabular Attention for Automated Alzheimer's Disease Prediction | ICCVW 2023 | DOI 10.1109/iccvw60793.2023.00261 | 多模态对比 + 用表格注意力调制影像特征，是「表格当条件」的先例，但没有 bag | 机制先例 |

## 四、电商多图 + 属性

| ID | 标题 | 会议/期刊 年份 | arXiv 或 DOI | 一句话做了什么 | 在我们的论证里充当什么 |
|---|---|---|---|---|---|
| m5product-dong2022 | M5Product: Self-harmonized Contrastive Learning for E-commercial Multi-modal Pretraining | CVPR 2022 | arXiv:2109.04275 · DOI 10.1109/cvpr52688.2022.02057 | 5 模态（图/文/表/视频/音频）电商预训练，6000+ 类、5000+ 属性；对比目标是商品级 1:1，SCALE 的自适应权重是**模态级**而非图级 | 基线 |
| product1m-2021 | Product1M: Towards Weakly Supervised Instance-Level Product Retrieval via Cross-modal Pretraining | ICCV 2021 | arXiv:2107.14572 · DOI 10.1109/ICCV48922.2021.01157 | 100 万+ 图-文对；此处的「多」指一张图里多个商品实例，不是一商品多图，常被误当 bag 先例 | 背景 |
| eclip-2023 | ECLIP: Learning Instance-Level Representation for Large-Scale Multi-Modal Pretraining in E-commerce | CVPR 2023 | arXiv:2304.02853 | 用一组可学习 instance query 在解码器里聚合图内商品实例 | 机制先例 |
| mivc-2024 | MIVC: Multiple Instance Visual Component for Visual-Language Models | WACV 2024 | arXiv:2312.17109 | 置换不变网络把变长图集压成一个表示插在现成 VLM 前面，并分析每张图对下游任务的贡献 | 撞车风险 |
| factorizedtransport-2026 | Factorized Transport Alignment for Multimodal and Multiview E-commerce Representation Learning | WSDM 2026 | arXiv:2512.18117 | 指出 VLM 只对齐标题与主图；训练期强调主视图、对辅视图随机采样（成本从 O(视图²) 降到每条常数），推理期把全部视图融合成单一缓存嵌入；OT 式对齐，无属性表 | 撞车风险 |
| agpis-kdd2022 | Automatic Generation of Product-Image Sequence in E-commerce (AGPIS) | KDD 2022 | arXiv:2206.12994 · DOI 10.1145/3534678.3539149 | 京东约 150 万商品：主图选择 + 去重 + 不合规内容检测（MUIsC 分类器），是 TIP「去重成一张」的上游工程来源 | 机制先例 |
| optproductimages-2018 | A Smart System for Selection of Optimal Product Images in E-Commerce | IEEE BigData 2018 (Industry & Government Track) | arXiv:1811.07996 · DOI 10.1109/BigData.2018.8622259 | 把一商品多图当一个集合，输出最优数量 + 最优质量 + 最优顺序 | 背景 |
| fashioniq-wu2019 | Fashion-IQ: A New Dataset towards Retrieval from Relative Captions | CVPR 2019 | arXiv:1905.12794 | 时尚检索，人类写的相对描述 + 派生视觉属性标签，提供「属性标签 + 相对描述」的标注范式 | 背景 |
| agman-2024 | Attribute-Guided Multi-Level Attention Network for Fine-Grained Fashion Retrieval (AG-MAN) | IEEE Access 2024 | arXiv:2301.13014 · DOI 10.1109/ACCESS.2024.3383785 | 属性引导多级注意力，但全部作用在单张图的特征层级与区域上，从不跨图 | 机制先例 |
| viewaware-vehicle-2023 | View-aware attribute-guided network for vehicle re-identification | Multimedia Systems 2023 | DOI 10.1007/s00530-023-01077-y | 车辆 re-ID 的多视角图像按视角组织 + 属性引导；有监督下游任务，视角是固定相机视角 | 机制先例 |
| multiviewfusion-vehicle-2023 | Multi-View Fusion based Attribute Network for Multi-Query Vehicle Re-identification | ICSP 2023 | DOI 10.1109/ICSP58490.2023.10248914 | 多张查询图融合成一个表征 + 属性网络，是车辆域「多图 → 一个表征」的做法 | 机制先例 |
| logitattention-2026 | Logit-Attention Divergence: Mitigating Position Bias in Multi-Image Retrieval via Attention-Guided Calibration | arXiv 2026 | arXiv:2605.11591 | 指出多图输入存在位置偏置：预测被输入顺序主导，而内部注意力其实对齐了相关证据；提出免训练的实例级校准 | 背景 |
| kgv-2024 | Robust Visual Representation Learning with Multi-modal Prior Knowledge for Image Classification Under Distribution Shift (KGV) | arXiv 2024 | arXiv:2410.15981 | 含 DVM-CAR 的分布偏移分类，多模态先验知识图谱 + 合成图 | 背景 |

## 五、集合级对比、部分相关与噪声对应

| ID | 标题 | 会议/期刊 年份 | arXiv 或 DOI | 一句话做了什么 | 在我们的论证里充当什么 |
|---|---|---|---|---|---|
| milnce-miech2020 | End-to-End Learning of Visual Representations from Uncurated Instructional Videos (MIL-NCE) | CVPR 2020 Oral | arXiv:1912.06430 | 一段叙述对应多个视频片段（一对多），用 MIL 形式的 NCE 处理错配；该族常见实现是对候选取 max（摘要只写到「capable of addressing misalignments」） | 机制先例 <!-- 冲突: lit2/a 表内标题写作「MIL-NCE: Multiple Instance Learning with Multiple Noise-Contrastive Estimation」，与 arXiv 返回题名不符；以「End-to-End Learning of Visual Representations from Uncurated Instructional Videos」为准 --> |
| supportset-2021 | Support-set bottlenecks for video-text representation learning | ICLR 2021 spotlight | arXiv:2010.02824 | 用 support set 表示视频侧，每条描述需由其他 support 样本的视觉表示加权重建，限制 support 规模形成瓶颈，避免池化 | 机制先例 |
| mmt-gabeur2020 | Multi-modal Transformer for Video Retrieval (MMT) | ECCV 2020 spotlight | arXiv:2007.10639 | 多模态 Transformer 联合编码视频的不同模态使各模态互相 attend，再聚合成视频表示 | 机制先例 |
| clever-yao2023 | CLEVER: Visually Grounded Commonsense Knowledge Acquisition | AAAI 2023 | arXiv:2211.12054 | 「一个实体对的一袋图 → 一条关系结论」，图实例无人工标注，靠远监督 + 对比注意力从袋中选出有信息量的实例 | 撞车风险 <!-- 已读 abs 页核对：原文 "formulates CKE as a distantly supervised multi-instance learning problem … from a bag of images about an entity pair without any human annotation on image instances … via a novel contrastive attention mechanism"。曾被另一路助手误判为"描述不符"，该判为误判 --> |
| filip-yao2021 | FILIP: Fine-grained Interactive Language-Image Pre-Training | arXiv 2021 | arXiv:2111.07783 | 用 patch 与 token 的最大相似度替代全局相似度，实现 late-interaction 式细粒度对比 | 机制先例 |
| bicor-2023 | BiCro: Noisy Correspondence Rectification for Multi-modality Data via Bi-directional Cross-modal Similarity Consistency | CVPR 2023 | arXiv:2303.12419 | 用「图→文」与「文→图」两个相似度矩阵的一致性给软标签并修正训练 | 机制先例 <!-- 冲突: 早期记作 arXiv:2303.12458（实为天体物理论文），核验后正确编号为 2303.12419，已按后者收录 --> |
| recon-2025 | ReCon: Enhancing True Correspondence Discrimination through Relation Consistency for Robust Noisy Correspondence Learning | CVPR 2025 | arXiv:2502.19962 | 不再只看相似度值，而看样本间关系的一致性来判真伪对应 | 机制先例 |
| disncl-2024 | Disentangled Noisy Correspondence Learning | arXiv 2024 | arXiv:2408.05503 | 把模态内/模态间信息解耦后再判噪，并引入软匹配目标（soft matching targets）建模多对多对应 | 机制先例 |
| npc-2023 | Negative Pre-aware for Noisy Cross-modal Matching | arXiv 2023 | arXiv:2312.05777 | 对负样本分布做先验感知与修正，避免把干净负样本当噪声剔除；明言用记忆效应 + GMM 筛高置信干净样本 | 机制先例 |
| selfdrop-2024 | Robust Noisy Correspondence Learning via Self-Drop and Dual-Weight | arXiv 2024 | arXiv:2412.06172 | 自丢弃 + 双权重抑制噪声样本的梯度贡献 | 机制先例 |
| acl-2023 | Cross-modal Active Complementary Learning with Self-refining Correspondence | NeurIPS 2023 | arXiv:2310.17468 | 主动互补损失 + 自精炼对应修正（带 momentum），摘要指出已有方法「过度记忆/过拟合」与「修正不可靠」 | 机制先例 |
| srem-2023 | Noisy Correspondence Learning with Self-Reinforcing Errors Mitigation | arXiv 2023 | arXiv:2312.16478 | 专门处理自训练/EM 交替优化中的误差累积放大 | 机制先例 |
| tripartition-2023 | Learning From Noisy Correspondence With Tri-Partition for Cross-Modal Matching | IEEE TMM 2023/2024 | DOI 10.1109/tmm.2023.3318002 | 把配对按可信度分成干净 / 不确定 / 噪声三类分别施加监督 | 机制先例 |
| evidential-2022 | Deep Evidential Learning with Noisy Correspondence for Cross-modal Retrieval | ACM MM 2022 | DOI 10.1145/3503161.3547922 | 为每个样本对预测 Dirichlet 证据量，按不确定性加权 | 机制先例 |
| metadatamil-2025 | Metadata Enriched Multi-Instance Contrastive Learning for High-Quality Facial Skin Visual Representations | Applied Artificial Intelligence 2025 | DOI 10.1080/08839514.2025.2462389 | 把元数据与多实例对比结合学面部皮肤图像表示；最接近「bag + 字段 + 对比」，但不做图像-表格对齐 | 撞车风险 |
| ncr-huang2021 | Learning with Noisy Correspondence for Cross-modal Matching (NCR) | NeurIPS 2021 | NeurIPS Proceedings（无 arXiv / 无 DOI） | 把「配对本身错了」单列为 noisy correspondence 范式，用记忆效应分干净/噪声子集 + co-teaching 修正 | 机制先例 <!-- 冲突: lit2/d 记为「无 arXiv 无 DOI、未入主表」；lit/a 已用 NeurIPS 官方页面核验，故收录，编号栏保留官方来源说明 --> |

## 六、图像-表格预训练谱系

| ID | 标题 | 会议/期刊 年份 | arXiv 或 DOI | 一句话做了什么 | 在我们的论证里充当什么 |
|---|---|---|---|---|---|
| tip-du2024 | TIP: Tabular-Image Pre-training for Multimodal Classification with Incomplete Data | ECCV 2024 | arXiv:2407.07582 · DOI 10.1007/978-3-031-72633-0_27 | 两阶段图-表预训练：ITC（行级对称 InfoNCE，`labels = torch.arange`）+ ITM（困难负样本取批内不匹配表示）+ MTM；DVM 176,414 对、17 特征、283 类，划分 70,565 / 17,642 / 88,207 | 基线 <!-- 冲突: 丢弃比例两说——lit/c 记 87.8%（按图像 176,414/1,451,784），lit2/a 记 82.4%（按每条广告 5.87 图只取 1 图）。分母不同，引用时须标明口径 --> |
| mmcl-hager2023 | Best of Both Worlds: Multimodal Contrastive Learning with Tabular and Imaging Data (MMCL) | CVPR 2023 | arXiv:2303.14080 · DOI 10.1109/cvpr52729.2023.02291 | 自称首个「图像 + 表格自监督对比训练单模态编码器」的框架（SimCLR + SCARF），UKB 40,000 人 + 120 临床特征，并在 DVM-CAR 验证；提出 LaaF | 基线 |
| stil-du2025 | STiL: Semi-supervised Tabular-Image Learning for Comprehensive Task-Relevant Information Exploration in Multimodal Classification | CVPR 2025 | arXiv:2503.06277 · DOI 10.1109/CVPR52734.2025.01449 | 把图-表预训练改成「极少量标注 + 大量无标注」，用 DCC 解耦对比一致性 + CGPL 共识伪标签 + PGLS 原型引导标签平滑；DVM 1% 标注 91.92 | 基线 |
| tgv-hasny2026 | Tables Guide Vision: Learning to See the Heart through Tabular Data (TGV) | WACV 2026 | arXiv:2503.14998 · DOI 10.1109/WACV61042.2026.00172 | 用表格相似度在 batch 内**跨受试者重配对**正负样本（不依赖同一图像的多个视图），做单模态图像侧对比自监督，kNN 零样本评估，并在车广告数据上验证 | 撞车风险 |
| rovlt-hasny2025 | No Data? No Problem: Robust Vision-Tabular Learning with Missing Values (RoVTL) | arXiv 2025-12（v2 2026-05） | arXiv:2512.19602 | 用 TIP 的 DVM 70,565 个训练对做表格缺失值鲁棒性：缺失率作数据增广 + Tabular More vs Fewer loss + gated cross-attention；配对仍是逐对 `(i, t)` | 基线 <!-- 冲突: lit2/e 记为「用图像生成合成表格数据来扩充训练」，lit/c 与 lit2/c 记为「表格缺失值鲁棒性、缺失率作数据增广」。以标题（Robust Vision-Tabular Learning with Missing Values）与两份更具体记录为准 --> |
| citab-fu2026 | Unleashing the Power of Image-Tabular Self-Supervised Learning via Breaking Cross-Tabular Barriers (CITab) | AAAI 2026 | arXiv:2512.14026 | 让预训练能跨「不同表格结构」（不同队列/医院）迁移，ADNI/AIBL 1,689 / 1,161 / 1,611 个 MRI-表格对；明写 positive pairs 来自 same sample | 背景 |
| time-luo2025 | TIME: TabPFN-Integrated Multimodal Engine for Robust Tabular-Image Learning | arXiv 2025 | arXiv:2506.00813 | 把 TabPFN 冻结成表格编码器接进图-表框架，解决表格编码器随机初始化与小样本过拟合 | 背景 |
| multimodalpfn-kim2026 | MultiModalPFN: Extending Tabular Foundation Models to Image and Text | CVPR 2026 | arXiv:2602.20223 | modality projector 把图像/文本投成「表格兼容」的 token，配 multi-head gated MLP + cross-attention pooler；池化发生在 token 层 | 背景 |
| tabpfnv2-hollmann2025 | Accurate predictions on small data with a tabular foundation model (TabPFN v2) | Nature 2025 | DOI 10.1038/s41586-024-08328-6 | 小样本表格分类的基础模型，是「表格基础模型接入」这一支的性能底座 | 背景 |
| dfpl-zhou2026 | Disentangled Fine-Grained Prototype Learning for Incomplete Image-Tabular Classification (DFPL) | arXiv 2026（预印本） | arXiv:2606.05455 | 缺模态 image-tabular 分类：SSPM 共享/模态特有原型分解 + PFA 原型引导细粒度对齐 + CMA 类感知多尺度聚合；分解单位是模态与原型，不是 bag 内某张图 | 撞车风险 |
| resilientvt-caruso2026 | Resilient Vision-Tabular Multimodal Learning under Modality Missingness | arXiv 2026 | arXiv:2605.12031 | MIMIC-CXR + MIMIC-IV；模态 token + masked self-attention + modality dropout | 背景 |
| mmap-kekwick2026 | MMAP: Multi-Modal Adaptive Pretraining for Longitudinal Medical Images | MICCAI 2026 Workshop on Multimodal Learning with Medical Tabular Data | arXiv:2609.26617 | sigmoid 式对比（原理上可拆成多正）+ 重建 + 来自表格基础模型的表格编码器 + missing token generator；AD 纵向影像 | 背景 |
| encoderchoice-2026 | The Importance of Encoder Choice: A Tabular-Image Study | arXiv 2026 | arXiv:2607.07756 | 系统比较表格编码器（含基础模型）在图-表设定下的贡献，结论是编码器选择比多数新融合模块更决定成败 | 背景 |
| saint-somepalli2021 | SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training | arXiv 2021 | arXiv:2106.01342 | 表格行内/行间注意力 + 对比预训练，可直接借用为表格编码器或增强策略 | 机制先例 |
| geovista-liu2026 | GeoViSTA: A Geospatial Vision-Tabular Alignment Model | arXiv 2026 | arXiv:2605.14406 | 网格化遥感影像 + 普查小区表格，双向 cross-attention + 联合 MAE；空间上「一块小区对应多张瓦片」结构同型，但它先聚合成记录级表示 | 机制先例 |
| isynctab-2026 | iStructTab: instruction-aware structured tabular encoder | ICPR 2026 | DOI 10.1007/978-3-032-31404-8_43 | 指令感知的结构化表格编码器，纯表格侧工作 | 背景 |
| afmrl-2026 | Asymmetric Fusion Modality Representation Learning (AFMRL) | ACL Findings 2026 | arXiv:2604.20135 · DOI 10.18653/v1/2026.findings-acl.704 | 非对称融合的模态表示学习，无 bag 设定 | 背景 |

## 七、难负样本与假负样本

| ID | 标题 | 会议/期刊 年份 | arXiv 或 DOI | 一句话做了什么 | 在我们的论证里充当什么 |
|---|---|---|---|---|---|
| supcon-khosla2020 | Supervised Contrastive Learning | NeurIPS 2020 | arXiv:2004.11362 | 给出「一个 anchor + 多个正样本」的标准目标，比较 sum-outside 与 sum-inside 两种形式（`L_out` 更好），ImageNet ResNet-200 top-1 81.4% | 机制先例 |
| debiasedcl-chuang2020 | Debiased Contrastive Learning | NeurIPS 2020 | arXiv:2007.00224 | 不问哪些是正样本，而是估计负样本中同类占比 ρ 并修正分母，给出下游分类泛化界 | 机制先例 |
| fnc-huynh2020 | Boosting Contrastive Self-Supervised Learning with False Negative Cancellation | arXiv 2020 | arXiv:2011.11765 | 无标签下在 ImageNet 1000 类中识别假负样本约 40% 准确率，消除/吸引两种策略带来 1% 标签微调下 +5.8% top-1 | 机制先例 |
| ifnd-chen2022 | Incremental False Negative Detection for Contrastive Learning | ICLR 2022 | arXiv:2106.03719 | 随训练进程增量检测并显式剔除假负样本；指出语义概念越多、假负危害越大 | 机制先例 |
| nnclr-dwibedi2021 | With a Little Help from My Friends: Nearest-Neighbor Contrastive Learning of Visual Representations (NNCLR) | ICCV 2021 | arXiv:2104.14548 | 把 latent 空间最近邻当额外正样本，ImageNet 线性评估 71.7%→75.6%、1% 标签下 53.8%→56.5% | 机制先例 |
| mafa-byun2024 | MAFA: Managing False Negatives for Vision-Language Pre-training | CVPR 2024 | arXiv:2312.06112 | 针对网络图文多对多造成的假负样本：挖出转成正样本 + ITC 标签平滑 + 分组 mini-batch 采样（GRIT） | 机制先例 |
| glofnd-balmaseda2025 | Discovering Global False Negatives On the Fly for Self-supervised Contrastive Learning (GloFND) | ICML 2025 | arXiv:2502.20612 | 把假负样本检测从 batch 内扩到全数据集、为每个锚点在线学阈值，单步开销与数据集规模无关 | 机制先例 |
| multipos-typos-sidiropoulos2024 | Improving the Robustness of Dense Retrievers Against Typos via Multi-Positive Contrastive Learning | ECIR 2024 | arXiv:2403.10939 | 干净的「多正样本 vs 单正样本」对照实验：每个 query 有多个拼写变异正样本，改用 multi-positive 对比后鲁棒性提升 | 机制先例 |
| multipos-passages-wang2026 | Training Dense Retrievers with Multiple Positive Passages | KDD 2026 | arXiv:2602.12727 | 系统比较 JointLH / SumMargLH / LSEPair 三种多正样本目标，并指出随机只采一个正样本（Rand1LH）是很强的基线 | 基线 |
| ance-xiong2021 | Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval (ANCE) | ICLR 2021 | arXiv:2007.00808 | 用全局索引异步刷新近似最近邻作为记录级难负样本 | 机制先例 |
| sampledebias-2023 | Sample-Specific Debiasing for Better Image-Text Models | MLHC 2023 | arXiv:2304.13181 | 按样本类概率做去偏的医学图像-文本工作（原文件标为已核实但与本问题关系较弱，未列入其正文，此处补录备查） | 机制先例 |

## 八、数据集与基准

| ID | 标题 | 会议/期刊 年份 | arXiv 或 DOI | 一句话做了什么 | 在我们的论证里充当什么 |
|---|---|---|---|---|---|
| dvmcar-2022 | DVM-CAR: A large-scale automotive dataset for visual marketing research and applications | IEEE BigData 2022 | arXiv:2109.00881 · DOI 10.1109/BigData55660.2022.10020634 | 1.4M 图 / 247,236 个唯一 Adv_ID / 899 车型 / 英国二手车广告十余年，平均 5.87 图每广告（最多 99），含 model specification 与销售信息表 | 数据来源 |
| multabench-arazi2026 | MulTaBench: A Benchmark for Multimodal Tabular Learning | NeurIPS 2026 (Spotlight) | arXiv:2605.10616 | 40 个数据集（图-表 + 文-表），核心概念是 target-aware representation，把「表格值本身是标签泄漏」系统化；没有多图切片 | 背景 |
| vtbench-jia2026 | VT-Bench: A Comprehensive Benchmark for Vision-Tabular Learning | arXiv 2026 | arXiv:2605.08146 | 14 个数据集、9 个领域、756K 样本、23 个模型，专门压图-表模型的泛化；同样没有多图切片 | 背景 |

---

## 核不上的条目（勿引用）

> 以下条目在原文件中被标为「未核实 / 核不上 / 待核实 / 仅检索命中未读摘要 / 编号无法确认」，一律不收录进上表，也不得作为论据引用。原因照抄原文件的说法。

| 标题 | 编号（原文件所记） | 被标未核实的原因 | 出处 |
|---|---|---|---|
| RINCE | 无（标题检索未命中） | 「RINCE 在 arXiv 标题检索中未命中，故不收录」 | `docs/lit/a_false_negatives.md` |
| Mitigating the Impact of False Negative in Dense Retrieval with Contrastive Confidence Regularization | 无（AAAI 2024，OJS 页面） | 「在 OJS 页面返回 503（维护中），作者与页码无法当场核实，故不收录」 | `docs/lit/a_false_negatives.md` |
| A Framework for Multiple-Instance Learning（Dietterich, Lathrop, Lozano-Pérez） | 无（NIPS 1997） | 「OpenAlex 有记录但 doi 为 null，未取到 arXiv ID 或 DOI，**未核实**（仅确认标题与 1997 年存在）」 | `docs/lit2/a_mil_bag.md` |
| EM-DD: An Improved Multiple-Instance Learning Technique（Zhang & Goldman） | 无（NIPS 2001） | 「检索未命中可核验 DOI/arXiv，**未核实**，故未写入正文表格」 | `docs/lit2/a_mil_bag.md` |
| MICLe | 记忆中 arXiv:2111.00805 | 「用 OpenAlex 按标题检索不到该工作（返回的是无关的人名/街名记录），按规则**剔除，不引用**」 | `docs/lit2/a_mil_bag.md` |
| TPMIL | 记忆中 arXiv:2305.00696 | 「OpenAlex 无对应记录，**剔除**」 | `docs/lit2/a_mil_bag.md` |
| Dense Contrastive Learning (DenseCL) | 记忆中 arXiv:2103.15923 | 「实为量子物理论文（*Floquet Engineering of Lie Algebraic Quantum Systems*, Phys. Rev. B）；未找到正确 ID，故不列入」 | `docs/lit2/d_set_contrastive.md` |
| FactorCL 等其他共享-特有方法 | 记忆中的 ID 未经验证 | 「为遵守『不凭记忆编 ID』的要求，不给出编号」，未列入 | `docs/lit2/d_set_contrastive.md` |
| SQID: Shopping Queries Image Dataset | arXiv:2405.15190（eCom@SIGIR 2024） | 「编号来自 arXiv 搜索页命中，但未核对 abs 页；其『每商品是否多图』未确认，故不引用」 | `docs/lit2/c_ecommerce_bag.md` |
| ABO: Dataset and Benchmarks for Real-World 3D Object Understanding | arXiv:2110.06199（CVPR 2022） | 「DOI 已核验，**未读摘要，未入主表**；属 3D 商品多视角数据，与设定有差距」 | `docs/lit2/c_ecommerce_bag.md` |
| VisRAG | arXiv:2410.10594 | 「编号已核验，**未读摘要，未入主表**」 | `docs/lit2/c_ecommerce_bag.md` |
| Code and Pixels / MT-CMTM | arXiv:2501.07304 | 「arXiv 搜索页命中，OpenAlex 按题名未命中，未读 abs 页」——**未核实** | `docs/lit2/c_ecommerce_bag.md` |
| SuperFashion | arXiv:2606.10697 | 「仅在检索结果中出现，未核到 abs 页与任何 DOI，不引用」——**未核实** | `docs/lit2/c_ecommerce_bag.md` |
| TIGER-FG | arXiv:2605.18434 | 「仅检索命中，**未核验**；未读 abs 页，不引用」 | `docs/lit2/c_ecommerce_bag.md` |
| Beyond Text | arXiv:2603.04836 | 「仅检索命中，**未核验**；未读 abs 页，不引用」 | `docs/lit2/c_ecommerce_bag.md` |
| Product Review Image Ranking | arXiv:2308.05390 | 「仅检索命中，**未核验**；未读 abs 页，不引用」 | `docs/lit2/c_ecommerce_bag.md` |
| Shopping Queries Dataset / ESCI benchmark | arXiv:2206.06588 | 「仅检索命中，**未核验**；与多图无关，本角度不需要」 | `docs/lit2/c_ecommerce_bag.md` |
| Which Negatives Matter? Ask Your Text Encoder | arXiv:2608.18521 | 「仅通过 OpenAlex 检索结果核到标题与年份（2026），**未读摘要**，不确定其负样本机制是否与记录级硬负样本重合」 | `docs/lit2/e_novelty_check.md` |
| iSyncTab | DOI 10.1007/978-3-032-37035-8_19 | 「仅核到 DOI 与标题，未读正文」 | `docs/lit2/e_novelty_check.md` |
| CFCML: Coarse-to-Fine Crossmodal Learning | arXiv:2603.20016 | 「从标题无法确定是『多成像模态』还是『同记录多张图』，**未读摘要**」 | `docs/lit2/e_novelty_check.md` |
| GAMF-Net | arXiv:2610.28129 | 「仅从 TIP 引用列表核到标题与 arXiv 号，**未读摘要**」 | `docs/lit2/e_novelty_check.md` |

### 附：条目已收录、但细节未核实的点（引用前需回原文确认）

- **Set Transformer**（`settransformer-lee2018`）——arXiv abs 页未标注会议；「ICLR 2019」属通行引用惯例，会议版本未单独核验。
- **DVCCA / VCCA-private**（`dvcca-wang2016`）——仅有 arXiv:1610.03454；常被引作 ICLR 2017 workshop，正式发表 venue 未核实。
- **MEDFORM**（`medform-jung2025`）——摘要只写「through MIL」，聚合算子是 attention 还是 mean 未核实。
- **TIP**（`tip-du2024`）——multimodal interaction module 是否以表格为 query 未核实（摘要级）。
- **HyperAdAgFormer**（`hyperadagformer-shiku2026`）——数据集规模与表格字段数未核实，摘要仅称 "the clinical dataset"。
- **2411.09822**（`stroke-ssl-delgrange2024`）——是否做切片选择或 3D 分块未核实（摘要级）。
- **M5Product**（`m5product-dong2022`）——「按商品级 1:1 对齐」沿用 `docs/lit/c_image_tabular.md` 的结论，本次未回原文重核 batch 构造。
- **ViTa**（`vita-zhang2025`）——「117 项表格特征」与平均池化原文措辞引自 `docs/lit/b_multiview_medical.md` 的全文核对，未重读全文。
- **DVM 丢弃比例**——87.8% 未重新计算（原始 1,451,784 图 / 247,236 广告 ≈ 5.87 图每广告；官方保留 176,414 对）。
- **「关键切片选择」专题**——arXiv API 后半段限流，`slice selection` / `key slice` 系列查询未跑完，属「未找到」而非「确认不存在」。
- **会议正式版检索**——未逐一会场爬 CVPR/ICCV/ECCV/NeurIPS 的 accepted papers 列表，OpenAlex 对 2026 proceedings 可能滞后 1–2 个季度。
- **`m5product` 等条目的「多图未被利用」判断**——若要在论文中作论据，建议回原文确认其 batch 构造。
