# 角度 A：错误负样本与多正样本对比学习

> 调研范围：方法侧（多正样本目标、去偏 / 假负样本感知损失、MIL-NCE 与一对多对齐、noisy correspondence、多实例聚合），目标回答"有没有人显式处理『一条表格记录对应多张图像』"。
> 核实方式：每一条都用 arXiv API（`export.arxiv.org/api/query`，按标题或 id 取回 `<title>` / `<author>` / `arxiv:comment` 字段）或 NeurIPS proceedings 页面逐条核对标题、作者、编号、发表信息；文中所有链接均已实际打开。不用无法核实的条目。

## 结论

在方法侧，把"一个锚点对上多个正样本"这件事本身早已成熟——SupCon 的 `L_out/L_in`、MIL-NCE 的 max-over-positives、以及一整条"假负样本检测/消除/降权"的线（debiased CL、FNC、IFND、NNCLR、GloFND、MAFA）都成立，且已有量化收益。但**没有任何一篇把这些目标用在"表格-图像"预训练上，也没有任何一篇把"同一实体 id 的多张图"当作正样本集合来构造**：它们的多正样本来自类别标签、语义最近邻、或网络图文的多对多噪声，而不是来自一条表格记录自身携带的多视图结构。最接近的三条邻接工作各自只缺一半：MIL-NCE 结构同型但领域是视频-文本，M5Product 有"表格+图像"但按商品级一对一对比，MAFA 处理同型问题但靠分组采样与标签平滑、没有表格侧 bag。因此这个空白是**方法组合上的空白**，不是"没人想到"的空白——这既支持它值得做，也意味着新颖性必须靠"表格侧 bag 结构 + 多正样本目标"的联合设计与消融来撑，而不能只靠"我们用了 SupCon"。

## 文献条目

1. **Supervised Contrastive Learning** · Prannay Khosla, Piotr Teterwak, Chen Wang, Aaron Sarna, Yonglong Tian, Phillip Isola, Aaron Maschinot, Ce Liu, Dilip Krishnan（2020）· NeurIPS 2020 · [arXiv:2004.11362](https://arxiv.org/abs/2004.11362)
   与本问题的关系：给出"锚点 + 多个正样本"的标准目标（对比了 sum-outside / sum-inside 两种形式，`L_out` 更好），是把行级对称 InfoNCE 直接升级成"同 Adv_ID 多图互为正样本"最省事的公式来源；但它的正样本集来自类别标签，不涉及"同一条记录的多视图"这种结构化分组。

2. **Debiased Contrastive Learning** · Ching-Yao Chuang, Joshua Robinson, Lin Yen-Chen, Antonio Torralba, Stefanie Jegelka（2020）· NeurIPS 2020 · [arXiv:2007.00224](https://arxiv.org/abs/2007.00224)
   与本问题的关系：不问"哪些是正样本"，而是估计"负样本里有多少其实是同类"（类概率 ρ），据此修正分母并给出下游分类的泛化界——对应"ITC 里同 Adv_ID 的另一视角图占了分母"的另一种处理路线（改分母而非改正样本集）；它的合成实验直接显示"从真正不同类里采负样本"就能提升，是本问题最贴近的动机证据。

3. **Boosting Contrastive Self-Supervised Learning with False Negative Cancellation** · Tri Huynh, Simon Kornblith, Matthew R. Walter, Michael Maire, Maryam Khademi（2020，Google Research）· arXiv 预印本（代码 `google-research/fnc`）· [arXiv:2011.11765](https://arxiv.org/abs/2011.11765)
   与本问题的关系：少见的**量化**假负样本伤害：无标签条件下在 ImageNet 1000 类中识别假负样本约 40% 准确率，消除/吸引两种策略带来 1% 标签微调下 +5.8% top-1；明确指出假负样本造成"丢弃语义信息 + 收敛变慢"两个后果——可直接移植为 DVM 上的"去偏 vs 多正样本"对照。

4. **Incremental False Negative Detection for Contrastive Learning** · Tsai-Shien Chen, Wei-Chih Hung, Hung-Yu Tseng, Shao-Yi Chien, Ming-Hsuan Yang（2021）· ICLR 2022 · [arXiv:2106.03719](https://arxiv.org/abs/2106.03719)
   与本问题的关系：给出一个对本问题很关键的条件性结论——**数据集语义概念越多、假负样本的负面影响越大**，并随训练进程动态检测、显式剔除；DVM-CAR 有 899 车型 / 多品牌层级、且同一广告的多视角图必然共现于 batch，属于它描述的高风险情形。

5. **With a Little Help from My Friends: Nearest-Neighbor Contrastive Learning of Visual Representations (NNCLR)** · Debidatta Dwibedi, Yusuf Aytar, Jonathan Tompson, Pierre Sermanet, Andrew Zisserman（2021）· ICCV 2021 · [arXiv:2104.14548](https://arxiv.org/abs/2104.14548)
   与本问题的关系：把 latent 空间最近邻当作额外正样本，ImageNet 线性评估 71.7%→75.6%、1% 标签下 53.8%→56.5%；说明"补正样本"本身（而不只是"去负样本"）能带来大幅收益，并且给出了"用相似度而非标签找正样本"的可替代方案——若不想依赖 Adv_ID 分组，这是最近的 baseline。

6. **End-to-End Learning of Visual Representations from Uncurated Instructional Videos（MIL-NCE）** · Antoine Miech, Jean-Baptiste Alayrac, Lucas Smaira, Ivan Laptev, Josef Sivic, Andrew Zisserman（2019）· CVPR 2020 Oral · [arXiv:1912.06430](https://arxiv.org/abs/1912.06430)
   与本问题的关系：**结构上与本问题最同型的一篇**——一段叙述文本对应多个视频片段（一对多），用 Multiple Instance Learning 形式的 NCE（对多个候选片段取 max）解决错配；把它对调成"一行表格 ↔ 多张视图图"几乎是逐项对应，是"表格侧 bag + 多实例对比"最直接的模板。

7. **MAFA: Managing False Negatives for Vision-Language Pre-training** · Jaeseok Byun, Dohoon Kim, Taesup Moon（2023）· CVPR 2024 · [arXiv:2312.06112](https://arxiv.org/abs/2312.06112)
   与本问题的关系：明确针对 VLP 中"网络图文天然多对多"造成的假负样本，做两件事——把假负样本挖出来转成正样本、对 ITC 损失做 label smoothing，并基于分组 mini-batch 采样（GRIT）；论文结论是处理假负样本可能比处理假正样本更重要。这是"ITC 层面去偏"最接近的工程配方，但它的分组来自文本相似度挖掘，没有表格模态、也没有 bag。

8. **Discovering Global False Negatives On the Fly for Self-supervised Contrastive Learning（GloFND）** · Vicente Balmaseda, Bokun Wang, Ching-Long Lin, Tianbao Yang（2025）· ICML 2025 · [arXiv:2502.20612](https://arxiv.org/abs/2502.20612)
   与本问题的关系：把假负样本检测从 batch 内扩到全数据集、为每个锚点在线学阈值，单步开销与数据集规模无关，并在图像与**图文**数据上验证；对应"同 Adv_ID 的图可能落在 batch 外"的现实（batch 内看不见的假负样本它也能抓）。

9. **Learning with Noisy Correspondence for Cross-modal Matching（NCR）** · Zhenyu Huang, Guocheng Niu, Xiao Liu, Wenbiao Ding, Xinyan Xiao, Hua Wu, Xi Peng（2021）· NeurIPS 2021 · [NeurIPS Proceedings](https://papers.nips.cc/paper_files/paper/2021/hash/f5e62af885293cf4d511ceef31e61c80-Abstract.html)
   与本问题的关系：把"配对本身错了"单列为 noisy correspondence 范式（区别于类别标签噪声），用记忆效应分干净/噪声子集 + co-teaching 修正；提供另一套语言：一表多图不是"负样本错"，而是"对应关系是一对多"，可以直接借用它的"软对应/置信度"机制给视图加权。

10. **Improving the Robustness of Dense Retrievers Against Typos via Multi-Positive Contrastive Learning** · Georgios Sidiropoulos, Evangelos Kanoulas（2024）· ECIR 2024 · [arXiv:2403.10939](https://arxiv.org/abs/2403.10939)
    与本问题的关系：一个干净、可复制的"多正样本 vs 单正样本"对照实验——每个 query 有多个拼写变异正样本，作者指出现有做法"假设单个正样本"是浪费，改用 multi-positive 对比后鲁棒性提升；可作为本设想在方法层面的最小可复现先例（同构但非表格、非图像）。

11. **Attention-based Deep Multiple Instance Learning** · Maximilian Ilse, Jakub M. Tomczak, Max Welling（2018）· ICML 2018 · [arXiv:1802.04712](https://arxiv.org/abs/1802.04712)
    与本问题的关系：bag 级置换不变聚合（attention pooling）的标准模块——把"一表的 N 张视图特征"压成一个 bag 向量再与表格对比，或反过来给每张视图打分；这是"表格侧 bag 结构"落地时最现成的组件，且自带可解释的实例权重（可用来验证模型是否真的在挑视角）。

12. **M5Product: Self-harmonized Contrastive Learning for E-commercial Multi-modal Pretraining** · Xiao Dong, Xunlin Zhan, Yangxin Wu, Yunchao Wei, Michael C. Kampffmeyer, Xiaoyong Wei, Minlong Lu, Yaowei Wang, Xiaodan Liang（2021）· CVPR 2022 · [arXiv:2109.04275](https://arxiv.org/abs/2109.04275)
    与本问题的关系：目前检索到的**唯一同时含 table 与 image 模态的大规模对比预训练数据集/方法**（5 模态：图像、文本、表格、视频、音频，商品为样本单元），并显式讨论不完整模态对与噪声；它证明"表格当模态做对比预训练"这条路可行，但其对比目标是商品级一对一、按摘要未见"同商品多图多正样本"的设计——是本空白在"表格+图像"一侧最近的天花板。

## 是否已解决"一表多图"问题

**未解决。**

理由分三层：

1. **在"表格-图像预训练"这条线上没有。** 用 arXiv API 检索 `abs:"tabular" AND abs:"image" AND abs:"pre-training"`（cs.CV）共 16 条命中，绝大多数是"表格结构识别"（把表格当图像解析）或"把 ViT 迁到纯表格"，真正做"表格 + 图像联合预训练"的只有 TIP 本体（[arXiv:2407.07582](https://arxiv.org/abs/2407.07582)，ECCV 2024）这一条。TIP 的 ITC 用行级 `arange` 标签、ITM 的困难负样本按批内 ITC 相似度采样（见 `docs/findings/pairing-evidence.md` 的代码核查），所以**只要样本是一表多图，同一条广告的其它视角就既是 ITC 的假负样本，又因为相似度高而更容易被抽成 ITM 的困难负样本**。需要与正文结论一起读的一点：官方 DVM 预处理已按 `Adv_ID` 去重（k=1，见 `pairing-evidence.md` 第 2 节；`_all_views` 只是"不限视角"的文件名后缀），因此这条机制在官方训练里不触发，只在 k>1 的数据上成立；DVM-CAR 数据集本身见 [arXiv:2109.00881](https://arxiv.org/abs/2109.00881)（IEEE BigData 2022）。这一点在检索到的文献里没有任何一篇讨论过。

2. **邻接工作只各占一半。** 有"多正样本目标"的（SupCon、MIL-NCE、multi-positive dense retrieval）都不涉及表格，也不涉及"分组 id 决定正样本集"；有"表格 + 图像对比预训练"的（M5Product，以及 TIP 自己）都停在样本级一对一；处理"同型假负样本问题"的（MAFA、GloFND、NCR）都面向网络图文或纯视觉，解法是"挖出假负样本再转正/降权"，而不是"利用一条记录天然携带的多视图结构"。MIL-NCE 是唯一在结构上一一对应的（一对多 + max over positives），但领域是视频-文本、且它的多实例来自时间片段而非"同一实体的多视角"。

3. **缺的是组合，不是零件。** 缺的具体是两件事同时到位：(a) 以分组 id（Adv_ID）为单位的**多正样本目标**，并且对称两项、以及 ITM 的二分类标签都要同步改成 bag 级；(b) 表格侧的 **bag 结构**——表格特征是整条记录的、不是某个视角的，因此对比应在"表 ↔ 视图集合"之间做（max / log-sum-exp / attention pooling），而不是"表 ↔ 单图"。现有文献里 (a) 和 (b) 分别有成熟组件，但没有一篇把它们接起来，也没有一篇报告过在"一表多图"数据上这样做相对行级 InfoNCE 的收益。

## 建议

1. **先量，再改。** 统计 DVM-CAR `_all_views` 里每个 `Adv_ID` 的图片数分布、以及一个 batch 内"同组碰撞率"（同 Adv_ID 出现 ≥2 次的 batch 占比）。如果碰撞率很低（例如 batch 256 下 <5%），假负样本假说在**训练动力学**上影响有限，收益会主要来自"多正样本正则化"，实验设计要按这个预期写。
2. **最小改动基线 = multi-positive InfoNCE。** 把 `models/losses.py` 的 `labels = torch.arange(...)` 换成按 `Adv_ID` 构造的 0/1 正样本掩码（SupCon `L_out` 形式），图像侧与表格侧两个方向都改；温度先保持 0.1 不动，避免一次改两个变量。
3. **ITM 必须同步改，否则改动会被抵消。** 当前 ITM 的 2B 个负对按 ITC 相似度采样，同组视图天然高分 → 被系统性抽成困难负样本。改为：(i) 采样时按 `Adv_ID` 屏蔽同组；(ii) 正对定义改成"表 ↔ 该组任一视图"（bag 级匹配）。
4. **bag 侧二选一，并做对照。** 方案 A：对 N 个视图相似度取 max / LSE（MIL-NCE 式），无需新参数；方案 B：attention pooling 得 bag 向量再对比（Ilse 式），可解释、可看视角权重。两者都测，因为方案 B 多出的参数会让"提升来自哪"变模糊。
5. **用对照把两种机制分开（这是审稿人一定会问的）。** 加一个"随机分组"对照：用随机打乱的伪 `Adv_ID` 做同样的多正样本训练。若收益与真分组相当，说明收益只是"多正样本正则化/有效负样本数变化"，而不是"修正了假负样本"——这会显著改变论文的卖点措辞。
6. **加一个低成本替代方案作上界/下界参照。** MAFA/GRIT 式的 group-aware mini-batch（尽量让同组不进同一 batch）不改变损失，也能缓解假负样本；把它作为"不改目标函数能做到多少"的参照，能反过来证明改目标的必要性。
7. **报告口径对齐 TIP。** DVM 下游分类同时报 complete / incomplete 两种表格设置（与 TIP 一致），并额外报对齐-均匀性指标或检索指标（Recall@k），否则分类精度的小幅提升无法归因到表征对齐改善。
8. **诚实的风险提示，先写进论文的 limitation。** 同一广告的不同视角图高度相似，把它们当正样本属于"容易的正样本"，可能降低 batch 的有效负样本量；必须报告 batch size 匹配对照，否则无法排除"只是等效缩小了 batch"这一解释。

## 检索记录（可复核）

- arXiv API 标题检索：`ti:"Supervised Contrastive Learning"`、`ti:"Learning with Noisy Correspondence"`、`ti:"RINCE"`、`ti:"Tabular-Image Pre-training"`、`ti:"M5Product"`、`ti:"Product1M"`、`ti:"Multimodal AutoML"`。
- arXiv API id 批量核对：`2007.00224,2104.14548,1912.06430,2304.13181,2011.11765`；`1802.04712,2109.00881`。
- arXiv API 摘要检索：`abs:"false negative" AND abs:contrastive AND cat:cs.CV`（93 条，取前 10 逐条读摘要）、`abs:"multiple positives" AND abs:contrastive`（28 条，取前 8）、`abs:"tabular" AND abs:"image" AND abs:"pre-training" AND cat:cs.CV`（16 条，取前 10）。
- 未采信的候选（诚实记录）：RINCE 在 arXiv 标题检索中未命中，故不收录；AAAI 2024《Mitigating the Impact of False Negative in Dense Retrieval with Contrastive Confidence Regularization》在 OJS 页面返回 503（维护中），作者与页码无法当场核实，故不收录；`Sample-Specific Debiasing for Better Image-Text Models`（[arXiv:2304.13181](https://arxiv.org/abs/2304.13181)，MLHC 2023）已核实但与本问题关系较弱（医学图像-文本、按样本类概率去偏），未列入 12 条正文。
