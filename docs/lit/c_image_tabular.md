# 角度 C:图像-表格预训练谱系(2023-2026)

> 调研范围:「图像/影像 + 结构化表格」多模态预训练的完整谱系,以及 TIP(arXiv:2407.07582)之后的引用者。目标回答:有没有已发表工作显式处理「一条表格记录对应多张图像」。
> 核实方式:①Semantic Scholar Graph API 取 TIP 的全部 53 条引用记录与 STiL 的 15 条引用记录,逐条看标题/年份/摘要;②能核到 arXiv 编号或 DOI 的逐条取回元数据(题名/作者/年份/期刊);③对最接近的 4 篇(TIP、STiL、ViTa、TGV、Cross-Tabular Barriers、No Data? No Problem)下载全文做正则检索,确认其配对方式;④Europe PMC 全文检索 `"image-tabular" AND "multiple images"`(命中 1 条,不相关:PlantInfoCMS, *Sensors* 2023, DOI 10.3390/s23115032);arXiv 摘要检索 `abs:"multiple images" AND abs:"tabular"` 返回 0 条,`all:"image-tabular"` 共 38 条已全量浏览。所有链接均为实际打开的 arXiv abs / DOI。

## 结论

**一句话:截至 2026 年 9 月的检索,没有任何一篇已发表工作把「一条表格记录 ↔ 它的多张图像」写进图像-表格预训练的目标函数,更没有一个专门的设定、数据集或评测。这个问题未解决。**

四条支撑:

1. **谱系是三代,但三代都没有碰样本粒度。** 第一代 MMCL(CVPR 2023)确立「SimCLR + SCARF 式表格增广」的两模态对比;第二代 TIP(ECCV 2024)把它做成「先预训练再微调」的两阶段流程,并引入 ITC/ITM/MTM 三任务;第三代分成两股——**STiL(CVPR 2025)往半监督走**(有限标注 + 大量无标注),**ViTa(MedIA 2025)、TGV(WACV 2026)、Cross-Tabular Barriers(AAAI 2026)往「配对怎么造」走**。第三代里最接近本问题的 ViTa 与 TGV 都承认了「同一记录的多个视图/多张切片」的存在,但**处理方式是聚合(pooling)或换配对对象,不是改损失的正样本集**。
2. **TIP 的 53 条引用里,没有一条主题是「一表多图」或「多正样本」。** 53 条按主题可切成:缺失/不完整模态(DFPL、CMML、Resilient VT、MMAP、GAUGE、DIS2 等,约占一半)、表格基础模型接入(TIME、MultiModalPFN、Encoder Choice)、基准与评测(MulTaBench、VT-Bench)、跨队列/跨表迁移(Cross-Tabular Barriers)、医学与工业落地(CARDIUM、GeoViSTA、单细胞多组学)、以及 2 篇综述。**最接近的三条**(TGV、ViTa、MaMA)分别只解决了一半,见下节。
3. **「多正样本」在方法侧早已成熟,但没人把它接到表-图这个设定上。** SupCon 的 `L_out/L_in`、MIL-NCE 的 max-over-positives、假负样本检测/降权一整条线都成立(见 [a_false_negatives.md](a_false_negatives.md));医学影像的「多切片→一条记录」也有成熟聚合方案(MIL attention pooling、ViTa、MEDFORM,见 [b_multiview_medical.md](b_multiview_medical.md))。所以这是**组合上的空白**,不是「没人想到」的空白。
4. **⚠ 一个必须先说清的前提问题(影响问题 4 的动机强度)。** 本任务的背景里写「官方 DVM 主配置用 `*_all_views`,同一广告的多张视角图各占一行」——这一条**经仓库核查不成立**。官方 `data/create_dvm_dataset.ipynb` 里 `image_data.drop_duplicates(subset=['Adv_ID'], inplace=True)` 是零缩进、两条分支都执行,`_all_views` 只是文件名后缀,含义是「不限制 `Predicted_viewpoint==0`」;`merge` 后 `assert data_df["Adv_ID"].is_unique` 通过,最终 176,414 行、每行一张图。详见 [../findings/pairing-evidence.md](../findings/pairing-evidence.md) 与 [../findings/images-per-record.md](../findings/images-per-record.md)。**后果:官方 TIP 的数据里 k=1,「同记录的其它视角图被当负样本」这件事在官方配置下根本不会发生(占比 0%)。** 文献侧的空白结论不受影响(没人做过),但「为什么值得做」的动机必须改成:原始 DVM 有 1,451,784 张图 / 247,236 个唯一 `Adv_ID`(均值 5.87 图/广告),**官方按 `Adv_ID` 去重后只用了 176,414 张,87.8% 的图像被丢弃**(去重与一对一损失相互配套:损失表达不了一表多图,预处理就把多图压成一图);要用上它们,就得先有一个能表达「一表多图」的目标。

## TIP 引用者与同期工作

按「和本问题的关系」分五组。**加粗**的是必须正面处理或正面打败的。

### (a) 直接接续 TIP 这条线(损失 / 监督信号)

- **STiL(CVPR 2025)**——同组后续,见下节专述。
- **ViTa(MedIA 2025)**——把 TIP 的两阶段模板搬到心脏 MRI:阶段一多视角多帧掩码重建,阶段二做图-表对齐。**关键:它把 6 个短轴 + 3 个长轴切片的所有 token 平均池化成一个向量,再和表格向量算行级对称 InfoNCE。**「一表多图」的矛盾在这里是被**聚合消灭**的:池化后每条记录只有一个向量,batch 内不可能出现同记录互为负样本。它是最强的「先聚合再 1:1」基线。
- **No Data? No Problem(2025)**——同样用 DVM 的 70,565 个配对,研究表格有缺失值时还稳不稳。全文检索只找到两处与配对相关:每对按 TIP 的做法做 `(i, t)` 一对一的增广,批量大小 `B`。**没有多图结构。**
- **Cross-Tabular Barriers(AAAI 2026)**——目标不是「一表多图」而是「一表多队列」:让图像表格预训练能跨不同表格(不同医院/队列)迁移。其配对定义写得很明确:`"positive pairs are formed by aligning image and tabular embeddings from the same sample"`,仍是样本级 1:1。

### (b) 不完整 / 缺失模态(和 TIP 副标题同源,但方向不同)

TIP 的 "Incomplete Data" 指训练/推理时表格或图像缺失;这一支把它做深:DFPL(细粒度原型 + 缺失模态)、CMML(上下文驱动的缺失模态)、Resilient VT(MIMIC-CXR + MIMIC-IV,模态 token + masked self-attention + modality dropout)、MMAP(sigmoid 对比 + 重建 + 来自表格基础模型的表格编码器 + missing token generator)、GAUGE(缺失模态下生成式对齐)、DIS2(分布偏移)。**共同点:缺的是「模态」,不是「同一记录的图的数量」。** 多模态缺失与多实例是正交的两件事,这一支全都没有把「一条记录的多张图」当正样本集合。

### (c) 表格基础模型 + 多模态

- **TabPFN v2(Nature 2025)**——小样本表格分类的基础模型,冻结当编码器用。
- **TIME(2025)**——直接把 TabPFN 冻结成表格编码器接进图-表框架。
- **MultiModalPFN(CVPR 2026)**——把图像/文本经 modality projector 投成「表格兼容的 token」,让表格基础模型直接吃掉多模态输入;配 multi-head gated MLP + cross-attention pooler。**它的 pooler 池化的是 token,不是图像实例,和「一表多图」无关。**
- **Encoder Choice(2026)**——系统比较表格编码器(含基础模型)在表-图设定下的作用,结论是编码器选择比多数「新融合模块」更决定成败。这条对本方案有用:多正样本带来的增益必须超过换编码器的增益才站得住。

### (d) 基准与评测

- **MulTaBench(NeurIPS 2026 Spotlight)**——40 个数据集(图-表 + 文-表),核心概念是 target-aware representation;它把「表格值本身是标签泄漏」这件事系统化了。
- **VT-Bench(2026)**——14 个数据集、9 个领域、756K 样本、23 个模型,专门压图-表模型的泛化。
- 两个基准都没有「一表多图」的切片。**这是一个可操作的空白:如果做,得自建评测切片(原始 DVM 的 5.87 图/广告天然可切)。**

### (e) 其他领域的「表格/结构化 + 影像」

- **HEALNet(NeurIPS 2024)**——WSI + 多组学 + 表格,模态缺失下的自适应融合(TCGA)。
- **CARDIUM(ICCV 2025 Workshop)**——胎儿超声/心超 + 产妇临床记录,cross-attention 融合。
- **GeoViSTA(2026)**——网格化遥感影像 + 普查小区表格,双向 cross-attention + 联合 MAE。**空间上「一块小区对应多张瓦片」的结构天然存在,但它按小区聚合成一条记录。**
- **脑卒中风险 SSL(NeurIPS 2024 AIM-FM Workshop)**——MRI + 临床表格自监督,多模态融合优于单模态。

## 文献条目

| # | 工作 | 年份/发表 | 配对方式 | 与本问题的关系 |
|---|---|---|---|---|
| 1 | MMCL (Hager et al.) | CVPR 2023 | 1 表 ↔ 1 图 | 谱系起点,定义了两模态对比 + 表格增广 |
| 2 | TIP (Du et al.) | ECCV 2024 | 1 表 ↔ 1 图,行级 `arange` | 要改进的对象本身 |
| 3 | STiL (Du et al.) | CVPR 2025 | 1 表 ↔ 1 图 + 无标注数据 | 同组后续,走半监督,不撞车 |
| 4 | ViTa (Zhang et al.) | MedIA 2025 | 多切片 → **平均池化** → 1:1 | 用聚合回避多图,是最强基线 |
| 5 | TGV (Hasny et al.) | WACV 2026 | 跨受试者按表格相似度配对 | 换配对对象消除假负样本,方向不同 |
| 6 | No Data? No Problem (Hasny et al.) | arXiv 2025 | 1:1(DVM 70,565 对) | 表格缺失值鲁棒性 |
| 7 | Cross-Tabular Barriers (Fu et al.) | AAAI 2026 | 1:1(跨队列表格) | 跨表迁移,不是跨图 |
| 8 | TIME (Luo et al.) | arXiv 2025 | 1:1 | TabPFN 冻结当表格编码器 |
| 9 | MultiModalPFN (Kim et al.) | CVPR 2026 | token 级 | 表格基础模型吃多模态输入 |
| 10 | TabPFN v2 (Hollmann et al.) | Nature 2025 | — | 表格基础模型底座 |
| 11 | MulTaBench (Arazi et al.) | NeurIPS 2026 | 1:1 | 评测基准,target-aware |
| 12 | VT-Bench (Jia et al.) | arXiv 2026 | 1:1 | 跨域泛化基准 |
| 13 | DFPL (Zhou et al.) | arXiv 2026 | 1:1 + 缺失模态 | 缺失模态 ≠ 多实例 |
| 14 | Resilient VT (Caruso et al.) | arXiv 2026 | 1:1 + modality dropout | EHR + 影像的缺失鲁棒 |
| 15 | MMAP (Kekwick et al.) | MICCAI 2026 WS | 1:1 + 缺失 | sigmoid 对比(可拆多正,但没用在这) |
| 16 | HEALNet (Hemker et al.) | NeurIPS 2024 | 多组学 + WSI 融合 | 跨模态注意力 + 缺失 |
| 17 | CARDIUM (Vega et al.) | ICCVW 2025 | 1:1 | 胎儿影像 + 临床记录 |
| 18 | GeoViSTA (Liu et al.) | arXiv 2026 | 瓦片 → 聚合 → 1:1 | 空间多瓦片被池化 |
| 19 | Encoder Choice (2026) | arXiv 2026 | 1:1 | 编码器选择 > 融合花样 |
| 20 | 脑卒中风险 SSL (Delgrange et al.) | NeurIPS 2024 WS | 1:1 | MRI + 表格自监督 |

**1. Best of Both Worlds: Multimodal Contrastive Learning with Tabular and Imaging Data** · Paul Hager, Martin J. Menten, Daniel Rueckert · CVPR 2023 · [arXiv:2303.14080](https://arxiv.org/abs/2303.14080)
谱系起点。SimCLR 框架 + SCARF 式表格增广,40,000 名 UKB 受试者 + 120 项临床特征,并在 DVM 汽车广告数据上验证;提出 LaaF(把标签当特征)与「用预训练特征做下游表格任务」。**它确立的假设是「一条记录一张图」,后面所有工作都继承了这个假设。**

**2. TIP: Tabular-Image Pre-training for Multimodal Classification with Incomplete Data** · Siyi Du, Shaoming Zheng, Yinsong Wang, Wenjia Bai, Declan P. O'Regan, Chen Qin · ECCV 2024 · [arXiv:2407.07582](https://arxiv.org/abs/2407.07582)
两阶段图-表预训练:ITC(行级对称 InfoNCE)+ ITM(行级匹配,困难负样本来自「mini-batch 里一条不匹配的表格/图像表示」)+ MTM(表格掩码重建,让图像信息参与表格重建)。数据:DVM 176,414 个图-表对(17 个特征:4 类别 + 13 连续;283 类),划分 70,565 / 17,642 / 88,207。**ITC 的 `labels = torch.arange(...)` 就是「一表一图」的形式化,也是本方案要改的那一行。**

**3. STiL: Semi-supervised Tabular-Image Learning for Comprehensive Task-Relevant Information Exploration in Multimodal Classification** · Siyi Du, Xin-Zhe Luo, Declan P. O'Regan, Chen Qin · CVPR 2025 · [arXiv:2503.06277](https://arxiv.org/abs/2503.06277) · [DOI 10.1109/CVPR52734.2025.01449](https://doi.org/10.1109/CVPR52734.2025.01449)
见本节末「STiL 专述」。

**4. Towards Cardiac MRI Foundation Models: Comprehensive Visual-Tabular Representations for Whole-Heart Assessment and Beyond (ViTa)** · Yundi Zhang, Paul Hager, Che Liu, Suprosanna Shit, Chen Chen, Daniel Rueckert 等 · Medical Image Analysis 2025 · [arXiv:2504.13037](https://arxiv.org/abs/2504.13037) · [DOI 10.1016/j.media.2025.103756](https://doi.org/10.1016/j.media.2025.103756)
42,000+ UKB 受试者,每例 6 个短轴切片 + 3 个长轴切片(每片 50 帧)+ 117 项表格特征。阶段一多视角多帧掩码重建;阶段二 CLIP 式对齐。**论文明确写「我们对图像和表格嵌入都做平均池化」**——一个受试者的所有切片先压成一个向量。**这是「一表多图」最直接的反面解法:不解决损失,而是消灭多图。**

**5. Tables Guide Vision: Learning to See the Heart through Tabular Data (TGV)** · M. Hasny, M. Di Folco, K. Bressem, Julia A. Schnabel · WACV 2026 · [arXiv:2503.14998](https://arxiv.org/abs/2503.14998) · [DOI 10.1109/WACV61042.2026.00172](https://doi.org/10.1109/WACV61042.2026.00172)
它正面处理了**假负样本**,但方向是「换配对对象」而非「改正样本集」:原文写「Instead of relying on different views of the same image for training, TGV defines pairs between different subjects in the batch based on their tabular similarity」,理由是「不同受试者可能有同一发现(如左/右同病),按身份配对会把它们错当负样本」。**它证明了在医学表-图里假负样本是真问题,但给的解是「跨受试者按表格相似度重配对」,不是「同记录多图互为正样本」。**

**6. No Data? No Problem: Robust Vision-Tabular Learning with Missing Values** · M. Hasny, L. Daza, K. Bressem, M. Di Folco, J. Schnabel · arXiv 2025 · [arXiv:2512.19602](https://arxiv.org/abs/2512.19602)
用 TIP 的 DVM 70,565 个训练对做表格缺失值鲁棒性。配对仍是逐对 `(i, t)` 增广,**没有用到同广告的其它图**。

**7. Unleashing the Power of Image-Tabular Self-Supervised Learning via Breaking Cross-Tabular Barriers** · Yibing Fu, Yunpeng Zhao, Zhitao Zeng, Cheng Chen, Yueming Jin · AAAI 2026 · [arXiv:2512.14026](https://arxiv.org/abs/2512.14026)
让预训练能跨「不同表格结构」(不同队列/医院)迁移,ADNI/AIBL 上 1,689 / 1,161 / 1,611 个 MRI-表格对。配对定义:`"positive pairs are formed by aligning image and tabular embeddings from the same sample"`。**跨表,不是跨图。**

**8. TIME: TabPFN-Integrated Multimodal Engine for Robust Tabular-Image Learning** · Jiaqi Luo, Yuan Yuan, Shixin Xu · arXiv 2025 · [arXiv:2506.00813](https://arxiv.org/abs/2506.00813)
把 TabPFN 冻结成表格编码器,解决「表格编码器随机初始化 + 小样本过拟合」。配对 1:1。

**9. MultiModalPFN: Extending Tabular Foundation Models to Image and Text** · Wall Kim, Chaeyoung Song, Hanul Kim · CVPR 2026 · [arXiv:2602.20223](https://arxiv.org/abs/2602.20223)
modality projector 把图像/文本投到「表格兼容」的 token 空间,配 multi-head gated MLP + cross-attention pooler。**池化发生在 token 层,和「一张表对多张图」无关,但它代表「表格基础模型直接吃多模态」这条新支线。**

**10. Accurate predictions on small data with a tabular foundation model (TabPFN v2)** · Noah Hollmann 等 · Nature 2025 · [DOI 10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6)
表格基础模型的性能底座,是(c)组所有工作的前提。

**11. MulTaBench: A Benchmark for Multimodal Tabular Learning** · Alan Arazi 等 · NeurIPS 2026 (Spotlight) · [arXiv:2605.10616](https://arxiv.org/abs/2605.10616)
40 个数据集(图-表 + 文-表),核心是 target-aware representation 与表格泄漏问题。**没有多图切片。**

**12. VT-Bench: A Comprehensive Benchmark for Vision-Tabular Learning** · Ziyi Jia, Zijian Cheng, Xinyue Zhang, Kunyang Yu, Zhi Zhou, Yufeng Li, Lanzhe Guo · arXiv 2026 · [arXiv:2605.08146](https://arxiv.org/abs/2605.08146)
14 个数据集、9 个领域、756K 样本、23 个模型。**同样没有多图切片。**

**13. Disentangled Fine-Grained Prototype Learning for Incomplete Image-Tabular Classification (DFPL)** · Feixiang Zhou 等 · arXiv 2026 · [arXiv:2606.05455](https://arxiv.org/abs/2606.05455)
缺失模态下的细粒度原型学习,三个基准。缺模态 ≠ 多实例。

**14. Resilient Vision-Tabular Multimodal Learning under Modality Missingness** · Camillo Maria Caruso, Valerio Guarrasi, Paolo Soda · arXiv 2026 · [arXiv:2605.12031](https://arxiv.org/abs/2605.12031)
MIMIC-CXR + MIMIC-IV;模态 token + masked self-attention + modality dropout。

**15. MMAP: Multi-Modal Adaptive Pretraining for Longitudinal Medical Images** · Fiona Kekwick, Matthew Baugh, Bernhard Kainz, Paul M. Matthews, Wenjia Bai · MICCAI 2026 Workshop on Multimodal Learning with Medical Tabular Data · [arXiv:2609.26617](https://arxiv.org/abs/2609.26617)
sigmoid 式对比(原理上可拆成多正)+ 重建 + 来自表格基础模型的表格编码器 + missing token generator;AD 纵向影像。**它的 sigmoid 损失是「多正样本」最省事的入口,但它没用在这个场景。**

**16. HEALNet: Multimodal Fusion for Heterogeneous Biomedical Data** · Konstantin Hemker, Nikola Simidjievski, Mateja Jamnik · NeurIPS 2024 · [arXiv:2311.09115](https://arxiv.org/abs/2311.09115)
WSI(万级 patch)+ 多组学 + 表格,迭代跨模态注意力,原生支持模态缺失(TCGA)。**patch 级多实例在这里被融合吸收,不是对比目标。**

**17. CARDIUM: A Multimodal Dataset for Fetal Ultrasound and Cardiac Analysis** · Daniela Vega 等(Pablo Arbeláez 组)· ICCV 2025 Workshop (CVAMD) · [arXiv:2510.15208](https://arxiv.org/abs/2510.15208) · [DOI 10.1109/ICCVW69036.2025.00129](https://doi.org/10.1109/ICCVW69036.2025.00129)
胎儿超声/心超 + 产妇临床记录,cross-attention 融合。**医学影像侧「一次检查多张图 + 一条记录」的典型数据形态,但配对仍按患者聚合。**

**18. GeoViSTA: A Geospatial Vision-Tabular Alignment Model** · Yuhao Liu, Sadeer Al-Kindi, Ashok Veeraraghavan, Guha Balakrishnan · arXiv 2026 · [arXiv:2605.14406](https://arxiv.org/abs/2605.14406)
网格化遥感影像 + 普查小区表格,双向 cross-attention + 联合 MAE。**空间上一个小区对应多张瓦片 —— 结构上和「一表多图」同型,但它选择先聚合成记录级表示。**

**19. The Importance of Encoder Choice: A Tabular-Image Study** · arXiv 2026 · [arXiv:2607.07756](https://arxiv.org/abs/2607.07756)
系统比较表格编码器(含基础模型)在图-表设定下的贡献。**对本方案的直接威胁:多正样本带来的增益必须明显超过「换个表格编码器」的增益,否则审稿人会问为什么不换编码器。**

**20. A Self-Supervised Model for Multi-modal Stroke Risk Prediction** · Camille Delgrange, Olga Demler, Samia Mora, Bjoern Menze, Ezequiel de la Rosa, Neda Davoudi · NeurIPS 2024 AIM-FM Workshop · [arXiv:2411.09822](https://arxiv.org/abs/2411.09822)
MRI + 临床表格自监督预训练,多模态融合优于单模态。配对 1:1。

### STiL 专述(问题 3)

**它做什么。** STiL 换的是**监督信号**,不是配对方式。问题设定从 TIP 的「全标注预训练」改成「**极少量标注 + 大量无标注**」(1% / 10%):它把图-表预训练当成半监督任务,在一个统一框架里同时用上带标注和不带标注的多模态样本。三个组件:

1. **DCC(disentangled contrastive consistency,解耦对比一致性)**——在模态内与模态间交互的基础上,把表示拆成「与任务相关的模态共享信息」和「模态特异信息」,用对比项约束两者;论文把要解决的问题叫 *Modality Information Gap*(单模态预训练偏向本模态信息,联合训练时任务相关信息被稀释)。原文摘要定位是「缓解模态信息鸿沟」。
2. **CGPL(consensus-guided pseudo-labeling,共识引导伪标签)**——用两条互补路径(监督分支 + 原型分支)对无标注样本产生预测,取两者「共识」作为伪标签,只保留高置信样本。
3. **PGLS(prototype-guided label smoothing,原型引导标签平滑)**——用类原型对伪标签做平滑,使 embedding 更平滑、特征更判别;作者强调它比基于图/记忆库的对比方法更省(存储:CoMatchM 2,560 / SimMatchM 7,056 / **STiL 286**;CAD 上 2,560 / 349 / **2**)。

**结果。** DVM(70,565 / 17,642 / 3,617,283 类,accuracy):1% 标注 **91.92(+2.99)**、10% **99.27(+0.52)**;UKBB CAD(AUC):1% **83.54(+2.41)**、10% **84.54(+0.72)**;Infarction(AUC):1% **82.64(+7.01)**、10% **84.14(+3.83)**。超参(DVM):α=0.2, β=3, γ=0.5, λp=1。消融显示三个组件都有贡献,但 DCC 单独加会扰动伪标签生成,加 PGLS 后才整体提升。

**和「多正样本」方案撞不撞车:不撞,而且互补。** 三条理由:

- **配对没动。** STiL 的每一条无标注样本仍然是「一行表格 + 一张图」,伪标签、原型、对比项都作用在**样本级**(跨样本的类级结构),没有一条公式涉及「同一记录的图之间互为正样本」。全文检索 `view` / `multi-view` / `multiple images` 的结果里,唯一相关的一句在附录数据说明:「(a) Samples with limited image information, where the views of cars are restricted due to shooting angles」——它把「视角受限」当**数据缺陷**记录,不当建模对象。
- **改的是标注预算,不是样本粒度。** 一个降标注、一个增图像;两者正交,组合起来正是「少标注 + 用上全部多视角图」,这恰好是工业场景(DVM)最想要的形式。
- **唯一的软性重叠**是 DCC 的「模态共享/特异解耦」和多正样本都想「让表示抓住记录级共性」;但 DCC 是在**样本之间**做一致性,多正样本是在**同一记录内部**做一致性,消融里可以分开归因。

**使用建议:** 如果做多正样本,STiL 应该被列为「可叠加的同期工作」而不是「竞争方案」;但反过来说,**STiL 已经证明了「同组能把 TIP 推到 SOTA」,那么审稿人也会问「为什么不直接上 STiL + 全部多视角图」——这正好是本文最该做的组合实验。**


## 是否已解决"一表多图"问题

**未解决。**

判据是三条同时成立才算「已解决」:(i) 目标函数把同一表格记录的多张图当正样本集;(ii) 有一个明确的设定/数据划分并报告 k>1 时的收益;(iii) 与「先聚合再 1:1」做过对照。**目前没有任何一篇同时满足,连 (i) 都没有。**

**证据链(三个方向交叉,结论一致):**

1. **引用检索(Google Scholar 式)。** Semantic Scholar 上 TIP 有 53 条引用记录,我把 53 条标题与年份全部过了一遍(另有 STiL 的 15 条)。命中「假负样本/多视图/多实例」语义的只有 TGV 一篇,而它做的是跨受试者重配对;其余集中在缺失模态、表格基础模型、基准、跨队列、领域落地。**没有一条的题目或摘要声称处理「一表多图」。**
2. **arXiv 全文检索。** 对最接近的 5 篇下载全文正则检索 `multiple (images|views)|multi-view|positive (pair|sample)|pooling`:ViTa 的答案是平均池化;Cross-Tabular Barriers 明写「same sample」;No Data? No Problem 是逐对增广;TGV 明写「不依赖同一图像的多个视图,而是跨受试者按表格相似度配对」;TIP 本身是 `arange`。**五篇里四篇把「多图」显式消灭或绕开,一篇(TGV)把它当假负样本但换了配对对象。**
3. **跨库兜底。** Europe PMC 全文 `"image-tabular" AND "multiple images"` → 1 条且不相关;arXiv 摘要 `abs:"multiple images" AND abs:"tabular"` → 0 条。**没有一个反向线索被漏掉。**

**三个「看起来像解决、实际不是」的陷阱,值得写进 related work 的对比表:**

- **聚合 = 消灭多图。** ViTa、GeoViSTA、HEALNet 都先把多图/多瓦片/多 patch 池化成一个表示。这确实让 batch 内不再有同记录互为负样本,但代价是**丢掉了实例级信息**,而且和 TIP 的「一行」形式完全兼容 —— 换句话说,它不需要改损失,也就不会暴露多图的价值。
- **MIL = 有监督聚合。** attention pooling 需要袋标签;在预训练阶段没有标签,这条路径要先解决「无标签怎么聚合」。
- **医学图-文的半个例外。** MaMA(IPMI 2025,arXiv:2409.18119)把「同一 study 的另一张视角图」采成正样本,是这条路上唯一有量化收益的正面证据(EMBED 上 BI-RADS 线性探测 bACC 39.75 / AUC 77.50,优于 MM-MIL 的 35.11 / 76.12)。但它是**图-文**(表格要先模板化成报告),每步只多采一张,等价于「把一行复制成两条 1:1 相加」,不是对整组图做多正样本 InfoNCE。详见 [b_multiview_medical.md](b_multiview_medical.md)。

**额外范围说明:** 本结论成立于「图像-表格(含图像-文-表)预训练」这个范围内、2023 至 2026 年 9 月、以及可检索的英文出版物 + arXiv。视频-文本、纯图文、纯表格三个领域里多正样本/多实例的做法都有,但都不涉及表格记录的结构(见角度 A)。

## 建议

**对「该空白值得做」:支持,但支持得比原设想弱,而且必须先修动机。** 分五点:

1. **空白是真的,但它是「组合空白」不是「发现空白」。** 多正样本目标(SupCon `L_out`、MIL-NCE 的 max-over-positives、sigmoid 对比)、医学多切片聚合(MIL/ViTa)、假负样本纠偏(TGV、debiased CL)——三块拼图都在,没人拼到表-图上。**这意味着:新颖性不能靠「我们用了多正样本」,只能靠「表格侧 bag 结构 + 多正样本目标」的联合设计、针对「一组图共享同一条表格」这个结构的专用目标,以及诚实的消融。**
2. **先修动机,这是最紧的一步。** 原背景「官方 `_all_views` 让同一广告多视角图各占一行、被当负样本」经仓库核查**不成立**:官方 `drop_duplicates(subset=['Adv_ID'])` 无条件执行,k=1。正确的动机链是:**原始 DVM 有 1,451,784 张图 / 247,236 个唯一 `Adv_ID`(均值 5.87),官方为迁就一对一损失只用了 176,414 张(87.8% 被丢弃)。** 要把这些图用起来,必须先有一个能表达「一表多图」的目标 —— 这条链成立,而且比原链更硬(有 5.87 这个数字),但它把论文定位从「修 bug」变成「**用上被丢弃的数据**」,实验设计也必须跟着变:必须在**重新引入多图采样**的数据上跑,而不是在官方 176,414 行上跑。
3. **必须正面打败聚合基线。** 审稿人第一个问题一定是「为什么不平均池化/attention pooling」。ViTa 已经在心脏 MRI 上把池化做到 SOTA;**表-图这条线上「先聚合再 1:1」是成熟的替代解,不是弱基线。** 建议的实验矩阵:池化(mean/attention)、1:1 随机采一张(官方做法)、多正样本 InfoNCE、SupCon `L_out`,同一数据同一编码器。
4. **可利用现成的结构,不必自造数据。** DVM 原始数据 5.87 图/广告天然构成 bag;UKBB 侧本地仓库每个受试者是一个 npy(`(210,210,3)`),本身也不是「一例一张图」。**这比「编一个新数据集」省力,也比「在官方 176,414 行上找残余重复」靠谱**(官方已按 `Adv_ID` 去重,残余为 0)。
5. **两条要提前想清楚的防守。** (a) **TGV 的挑战**:它已经论证了「同记录多图」不是唯一的假负样本来源,跨受试者的相似病例才是;如果多正样本只在「同广告多视角」上有效、在跨受试者相似病例上无效,增益的来源就会被质疑为「数据变多」而不是「损失变对」。**必须做一个「多图 vs 多图 + 跨记录相似正样本」的对照。** (b) **Encoder Choice 的挑战**:换表格编码器(尤其 TabPFN 类基础模型)可能吃掉大部分增益,**编码器必须固定**,否则增益归因不清。

**一句话给作者:空白成立、可做,但卖点要从「官方把同广告的图当负样本」改成「官方按 `Adv_ID` 去重,丢掉了 87.8% 的图像;要用上它们就得换目标」,并且必须在重新引入多图采样的数据上、打败池化基线与固定编码器两个前提下才算数。**
