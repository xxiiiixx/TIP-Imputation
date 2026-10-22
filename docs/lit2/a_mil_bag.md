# 角度 A：多实例学习（MIL）与集合型表示学习 —— 为「bag 级图像-表格对比预训练」做的检索

检索日期：2026-02 ｜ 检索人：文献调研（角度 A）｜ 目标对象：TIP（ECCV 2024, arXiv:2407.07582）的 bag 化改造

## 0. 结论摘要（先看这 7 行）

1. **"把图平均池化再和表格做 InfoNCE"确实就是多视角学习的 mean pooling 基线**，而且这个判断有理论依据：Deep Sets 证明置换不变函数的一般形式就是 `ρ(Σφ(x))`，mean/sum pooling 是这套骨架里最"通用但饱和"的一档，单靠换池化拿不到新意。
2. MIL 里真正"非池化"的机制只有三类：**注意力加权（可解释的实例权重）**、**实例间交互（集合内 self-attention）**、**实例选择/关键实例发现（硬选择或伪标签）**。第三类是对付"bag 内部分示例不相关"的主力。
3. **对比学习 × MIL 已经有成熟配方**：MIL-NCE 的 `max over instances` 是最简的"软匹配"；DSMIL、迭代自步监督对比、SC-MIL 则把实例级对比当作 bag 级目标的正则/前置。
4. **"结构化属性作为条件去调制示例聚合"确实存在**，最直接的是病理多模态的 MCAT / MCAT-OT（用基因组学特征当 query，对 WSI patch 集做 co-attention 聚合），但它们是**有监督生存预测**，不是对比预训练。
5. **"bag 级对齐 + 部分示例不相关"在对比学习里被处理过**，但机制是实例选择/伪标签/鲁棒损失，**不是**在 bag-文本 InfoNCE 内部做 OT/EM 式的实例-字段软对应——这个格子是空的。
6. **"MIL 式 bag + 表格字段一起做对比预训练"没有找到任何一篇**。标题层面 `multiple instance` × `tabular` 在 OpenAlex 上命中 **0 条**（阴性检索，见 §5）。
7. 因此对我们最有利的定位不是"换个聚合算子"，而是**"用表格字段条件化聚合 + 容忍 bag 内无关图"的对比目标**：三个可移植机制（MCAT 式条件聚合、MIL-NCE 式 max-over-instances、DSMIL 式关键实例 + 实例级对比）都能与 mean pooling 基线做干净对照。

**核验方式**：arXiv 官方 API（`export.arxiv.org/api/query`）在本会话不可用（重定向到 http 后失效），Semantic Scholar 返回 429，故改用 **OpenAlex works API**（`doi:` 过滤批量核验，返回 DOI→标题→年份）＋ **Crossref** 交叉验证，关键条目另取 **arXiv abs 页 / CVF Open Access 页**核对摘要。下表每一条的 DOI 或 arXiv ID 都是实际解析出对应标题的，未核实的一律单列在 §5。

---

## 1. 文献表（25 条主条目）

| 标题 | 会议/年份 | arXiv/DOI | 一句话做了什么 | 聚合/机制 | 是否处理多示例 | 与我们的关系 |
|---|---|---|---|---|---|---|
| Attention-based Deep Multiple Instance Learning | ICML 2018 | arXiv:1802.04712 | 把 MIL 写成 bag 标签的 Bernoulli 似然，提出置换不变的 attention 聚合，权重可读 | attention pooling（含 gated 变体） | 是（核心） | 现成的 bag 聚合器；注意力权重可直接用来查"模型挑了哪张图" |
| Deep Sets | NeurIPS 2017 | arXiv:1703.06114 | 证明置换不变函数必为 `ρ(Σφ(x))` 形式，给出 set encoder 骨架 | sum/mean decomposition | 是（理论） | 说明"只换池化"在原理上不构成新机制 |
| Set Transformer | arXiv 2018 | arXiv:1810.00825 | 用 attention 建模集合内元素交互，inducing points 把复杂度降到线性 | self-attention over instances | 是 | 让 bag 内图先互相交互再聚合，而非独立编码后池化 |
| Multiple instance learning: A survey of problem characteristics and applications | Pattern Recognition 2018 | 10.1016/j.patcog.2017.10.009 | MIL 假设的分类学（standard/collective 等）＋ 算法与应用综述 | 综述（含 EM-DD、MILES、APR 等） | 是 | 给"bag 里只有少数示例相关"标准语言：standard assumption / witness rate |
| mil-benchmarks: Standardized Evaluation of Deep Multiple-Instance Learning Techniques | arXiv 2021 | arXiv:2105.01443 | 把多种 deep MIL 放到统一的预处理与评测协议下比较 | 基准比较 | 是 | 直接回答"max/mean/attention 到底差多少" |
| A Comparison of Five Multiple Instance Learning Pooling Functions for Sound Event Detection with Weak Labeling | ICASSP 2019 | 10.1109/icassp.2019.8682847 | 在弱标签声音事件检测上横向比较五种 MIL pooling | max/mean/attention 等五种 | 是 | 聚合算子的经验对照，可作"基线要打几个"的依据 |
| MILES: Multiple-Instance Learning via Embedded Instance Selection | IEEE TPAMI 2006 | 10.1109/tpami.2006.248 | 用"嵌入实例选择"把 bag 表示成与原型集的相似度向量 | instance-prototype 嵌入 + 1-norm SVM | 是 | "实例选择即 bag 表示"的早期范式，原型类方法的源头 |
| MIL-NCE: Multiple Instance Learning with Multiple Noise-Contrastive Estimation | CVPR 2020 | arXiv:1912.06430 | 视频片段与叙述文本非一一对齐，用 MIL 形式的 NCE 对候选取 max | max-over-instances NCE | 是 | 结构最同型：bag ↔ 文本，且天然容忍不相关实例 |
| Dual-stream MIL (DSMIL) | CVPR 2021 | 10.1109/cvpr46437.2021.01409 | 实例流取 max ＋ 关键实例引导的 bag 级注意力；自监督对比学实例表示 | max + attention 双流；instance contrastive | 是 | "关键实例 + 实例级对比"的组合，正对"部分图不相关" |
| CLAM: Data-efficient and weakly supervised computational pathology | Nature Biomedical Engineering 2021 | 10.1038/s41551-020-00682-w | 聚类约束的 attention 聚合 + 实例级弱监督分支，数据高效 | attention + clustering constraint | 是 | 实例级分支给 bag 提供额外监督，小数据下有用 |
| TransMIL: Transformer based Correlated Multiple Instance Learning | NeurIPS 2021 | arXiv:2106.00908 | 用 Transformer + PPEG 显式建模实例间相关性 | self-attention + 位置编码 | 是 | bag 内交互；1–4 张图时几乎无额外成本 |
| DTFD-MIL: Double-Tier Feature Distillation MIL | CVPR 2022 | 10.1109/cvpr52688.2022.01824 | 把大 bag 拆成伪 bag，做双层特征蒸馏 | pseudo-bag + 双层 MIL | 是 | 我们的 bag 只有 1–4 图，不适用；但"bag 拆分/重组"思路可反用 |
| HMIL: Hierarchical Multi-Instance Learning | IEEE TMI 2024 | 10.1109/tmi.2024.3520602 | 层次化多实例学习做细粒度 WSI 分类 | 层次聚合 | 是 | "实例→bag→更高层"的层次结构先例，对应"图→bag→记录" |
| Multiple Instance Learning via Iterative Self-Paced Supervised Contrastive Learning | CVPR 2023 | 10.1109/cvpr52729.2023.00327 | 无实例标签时，迭代自步生成实例伪标签并做监督对比 | 伪标签 + instance contrastive | 是 | 没有实例级标签时"如何得到实例级监督"的关键机制 |
| Rethinking MIL for WSI Classification: A Good Instance Classifier Is All You Need | IEEE TCSVT 2024 | 10.1109/tcsvt.2024.3400876 | 主张把力气放在实例分类器（用对比/自监督预训练），聚合结构其次 | instance-classifier first | 是 | 直接支持"先把单图学强，再谈聚合"的路线 |
| SC-MIL: Supervised Contrastive MIL for Imbalanced Classification in Pathology | WACV 2024 | 10.1109/wacv57701.2024.00776 | 监督对比 + MIL，专门处理类不平衡 | supervised contrastive（实例+bag） | 是 | 类不平衡下 bag 级对比的配方 |
| Contrastive Multiple Instance Learning: An Unsupervised Framework for Learning Slide-Level Representations | Cancers 2022 | 10.3390/cancers14235778 | 完全无标签，用 bag 级对比学切片级表示 | bag-level contrastive | 是 | bag 级对比最直接的先例 |
| Contrastive Multiple Instance Learning for Weakly Supervised Person ReID | arXiv 2024 | arXiv:2402.07685 | 弱监督 ReID 中用对比 MIL，bag = 同一身份的多张检测框 | contrastive MIL | 是 | 与"一条记录多张图"最接近的应用形态 |
| Prototypical Contrastive Learning of Unsupervised Representations (PCL) | arXiv 2020 | arXiv:2005.04966 | 用聚类中心（原型）当对比锚点，替代纯实例对 | prototype anchors | 否（单实例） | 若 bag 表示要"类级"而非"实例级"锚点，这是替代方案 |
| LNPL-MIL: Learning from Noisy Pseudo Labels | ICCV 2023 | 10.1109/iccv51070.2023.01965 | 用带噪伪标签提升 MIL 的实例级学习 | 去噪伪标签 | 是 | bag 内噪声的一种处理路径 |
| Multiple instance learning with noisy labels based on symmetry loss | Applied Soft Computing 2025 | 10.1016/j.asoc.2025.112795 | 用对称损失（symmetric loss）抵抗 MIL 标签噪声 | 鲁棒损失/重加权 | 是 | 重加权一族的现成实现思路 |
| Sparse Network Inversion for Key Instance Detection in MIL | ICPR 2021 | 10.1109/icpr48806.2021.9413230 | 通过稀疏网络反演定位 bag 中的关键实例 | key instance detection | 是 | 提供"哪张图是关键"的可评估指标 |
| TIP: Tabular-Image Pre-training for Multimodal Classification with Incomplete Data | ECCV 2024 | 10.1007/978-3-031-72633-0_27 / arXiv:2407.07582 | 行级对称 InfoNCE + ITM + 表格掩码重建，图像-表格对比预训练 | 一对一对比（单图/记录） | 否 | 我们的基线；其预处理把多图丢成 1 张 |
| Best of Both Worlds: Multimodal Contrastive Learning with Tabular and Imaging Data | CVPR 2023 | 10.1109/cvpr52729.2023.02291 | 图像 + 表格的对比预训练（UK Biobank） | 一对一对比 | 否 | 图像-表格对比的直接先例 |
| Multimodal Contrastive Learning and Tabular Attention for Automated Alzheimer's Disease Prediction | ICCVW 2023 | 10.1109/iccvw60793.2023.00261 | 多模态对比 + 用表格注意力调制影像特征 | tabular attention（条件调制） | 否 | "表格当条件"的先例，但没有 bag |
| Multimodal Co-Attention Transformer for Survival Prediction in Gigapixel WSIs (MCAT) | ICCV 2021 | 10.1109/iccv48922.2021.00398 | 基因组学特征当 query，对 WSI patch 集做 dense co-attention 聚合；可解释、并降低 bag 空间复杂度 | co-attention 条件聚合 | 是（bag = patch 集） | **Q1 的核心答案**：结构化属性调制示例聚合 |
| Metadata Enriched Multi-Instance Contrastive Learning for High-Quality Facial Skin Visual Representations | Applied Artificial Intelligence 2025 | 10.1080/08839514.2025.2462389 | 把元数据与多实例对比结合，学面部皮肤图像表示 | metadata + MIL contrastive | 是 | 最接近"bag + 字段 + 对比"，但目标不是图像-表格对齐 |
| M5Product: Self-harmonized Contrastive Learning for E-commercial Multi-modal Pretraining | CVPR 2022 | 10.1109/cvpr52688.2022.02057 | 电商多模态（表格属性 + 图）自协调对比预训练 | 商品级对比 | 部分（商品多图，样本级配对） | 电商版 TIP，同样没把多图当 bag |
| SAINT: Improved Neural Networks for Tabular Data via Row Attention and Contrastive Pre-Training | arXiv 2021 | arXiv:2106.01342 | 表格行内/行间注意力 + 对比预训练 | row attention + contrastive | 否 | 表格侧编码器与增强方案 |
| FiLM: Visual Reasoning with a General Conditioning Layer | AAAI 2018 | 10.1609/aaai.v32i1.11671 | 用条件向量生成 feature-wise 仿射调制（γ, β） | conditioning（γ/β） | 否 | 把"表格当条件"落到聚合算子上的最简实现 |

> 表中 `是否处理多示例` 的"是"指该工作显式把样本建模成 bag/集合；TIP、Best of Both Worlds、SAINT、FiLM 都是样本级或单模态，故为"否"。

---

## 2. 主题要点

### 2.1 聚合算子：为什么"只换池化"不够
- Deep Sets（arXiv:1703.06114）给出置换不变性的通用形式 `ρ(Σφ(x))`：mean、sum、max 都是它的特例。也就是说，**mean pooling 不是"弱基线"，而是这一族里最没有假设的一档**；要产生机制上的差别，必须让 `φ` 依赖 bag 内其他元素（交互）或依赖外部条件（表格），否则改的是 `ρ`，不改变信息流。
- Ilse 等（arXiv:1802.04712）的贡献不只是"attention 比 mean 好"，而是把 bag 标签写成 Bernoulli 似然、从而让实例权重成为可解释的中间量。对我们的直接用处：**注意力权重是一个可评估的产物**——可以直接检验"模型是不是在挑和表格字段一致的图"。
- Set Transformer（arXiv:1810.00825）与 TransMIL（arXiv:2106.00908）代表"交互型"：先让实例互相看，再聚合。我们的 bag 只有 1–4 个元素，交互成本可忽略，这是**便宜且能写进消融**的选项。
- 经验对照类工作：ICASSP 2019 的五种 pooling 比较（10.1109/icassp.2019.8682847）与 mil-benchmarks（arXiv:2105.01443）说明聚合算子的差距高度依赖任务与 bag 大小；**不能只引一篇就断言 attention 更好**，我们的消融必须自己跑 max/mean/attention 三档。

### 2.2 bag 级 vs 实例级目标
- 两条路线的分歧在 "Rethinking MIL: A Good Instance Classifier Is All You Need"（10.1109/tcsvt.2024.3400876）：它主张实例分类器（用对比/自监督预训练）比复杂聚合更关键。对我们是个警告：**如果单图编码器没学好，bag 机制再花也测不出增益**。
- 实例级监督的来源：DSMIL（10.1109/cvpr46437.2021.01409）用关键实例引导 + 自监督对比；迭代自步监督对比（10.1109/cvpr52729.2023.00327）在没有实例标签时用 bag 标签迭代生成伪标签；SC-MIL（10.1109/wacv57701.2024.00776）在类不平衡下用监督对比；CLAM（10.1038/s41551-020-00682-w）用聚类约束的注意力 + 实例分支。
- bag 级对比：Cancers 2022 的 Contrastive MIL（10.3390/cancers14235778）是无标签 bag 级对比的干净先例；弱监督 ReID 的 CMIL（arXiv:2402.07685）形态上最像我们（bag = 同一身份的多张图）。
- 层次化对比：HCSC（10.1109/cvpr52688.2022.00948）在"图像内区域→图像→类原型"三级做对比；HMIL（10.1109/tmi.2024.3520602）做层次化 MIL。它们给"图→bag→记录"的三层对比提供了现成结构，但都没有表格侧。

### 2.3 bag 内噪声与部分相关（这是我们的核心难点）
- 标准语言在 Carbonneau 综述（10.1016/j.patcog.2017.10.009）里：**standard MIL assumption**（bag 为正 ⟺ 至少一个实例为正）与 **witness rate**（正实例占比）。我们的设定正是 witness rate < 1：一条广告的多张图里，只有一部分和表格字段（价格/尺寸/品牌）真正对应。
- 处理手段有四族：
  1. **硬选择/关键实例**：MILES 的嵌入实例选择（10.1109/tpami.2006.248）、稀疏网络反演做关键实例检测（10.1109/icpr48806.2021.9413230）、DSMIL 的关键实例引导注意力。
  2. **伪标签 + 自步**：迭代自步监督对比（CVPR 2023）、LNPL-MIL（10.1109/iccv51070.2023.01965）。
  3. **鲁棒损失/重加权**：对称损失（10.1016/j.asoc.2025.112795）。
  4. **max 型聚合本身**：MIL-NCE 的 `max over instances` 把"只要有一个对上就算对上"直接编码进损失，不需要额外模块。
- 多示例多标签（MIML，Zhou & Zhang，10.1016/j.artint.2011.10.002）是另一条相关线：一条 bag 对应多个标签，和我们"一条记录多个字段各自可能对应不同图"的结构相似，但没被用到对比预训练上。

### 2.4 图像 + 表格的预训练现状
- 一对一那条线：TIP（10.1007/978-3-031-72633-0_27）、Best of Both Worlds（10.1109/cvpr52729.2023.02291）、M5Product（10.1109/cvpr52688.2022.02057）。**共同点：一条记录配一张图，多图要么丢弃、要么在样本级随机取一张。**
- 表格当条件那条线：FiLM 的仿射调制（10.1609/aaai.v32i1.11671）、Alzheimer 的 tabular attention（10.1109/iccvw60793.2023.00261）、MCAT 的 co-attention 条件聚合（10.1109/iccv48922.2021.00398）与 MCAT-OT（10.1109/iccv51070.2023.01942）。
- 表格侧自监督：SAINT（arXiv:2106.01342）的行内/行间注意力 + 对比预训练，可直接借用为表格编码器或增强策略（TIP 已有 MTR，二者可对照）。

---

## 3. 三个问题的回答

### Q1：MIL/集合学习里，表格或结构化属性作为条件去调制示例聚合，出现过吗？

**出现过，但只在医学多模态、且都是有监督任务。**

- **MCAT（ICCV 2021，10.1109/iccv48922.2021.00398）是最直接的一例**。它的做法是把 WSI 当作 bag（patch 集），把基因组学测量当作另一模态的向量，做 WSI↔基因组学的 dense co-attention：patch 表示去 attend 基因表示（原文表述是"学习组织学 patch 在预测生存时如何 attend 到基因"），聚合结果再进 Transformer。摘要还明确说 co-attention 变换**降低了 WSI bag 的空间复杂度**，从而让 Transformer 能当 MIL 的通用 backbone。这就是"外部结构化属性作为 query/条件去调制示例聚合"的完整形态。
- 同族工作 MCAT-OT（ICCV 2023，10.1109/iccv51070.2023.01942）把 co-attention 换成最优传输并加全局结构一致性，说明这条线在被持续改进——**但仍是生存预测，没有对比预训练**。
- 属性引导的另一支：Attribute-Guided Multiple Instance Hashing（IEEE TMM 2022，10.1109/tmm.2022.3190222）用属性引导多示例哈希做跨模态零样本检索；但这里的"属性"是类语义属性，不是一条记录的字段。
- MIL 内部叫 "attribute" 的工作（如 AttriMIL，10.1016/j.media.2025.103631）指的是**实例自身的属性**，从实例属性视角重构注意力权重，**不是外部表格条件**——这个区别很容易被误引，需要说清。
- 通用算子层面，FiLM（10.1609/aaai.v32i1.11671）的 `γ, β = f(condition)` 是把"表格 → 聚合权重"落地的最省事写法（例如用表格嵌入生成每个实例的 gate）。
- **阴性证据**：OpenAlex 标题层面 `"multiple instance"` × `tabular` 命中 **0 条**；`"multiple instance"` × `metadata` 命中 3 条，且都是把元数据当普通输入特征（如声学 COVID 检测、版画研究），没有做条件调制聚合。

**判断**：机制存在（MCAT 系），但**没有一篇把"记录级表格字段"用作 MIL bag 聚合的条件、并放到对比预训练里**。这对我们是好消息：机制可以借，组合是新的。

### Q2：「bag 级对齐 + 部分示例不相关」在对比学习里被处理过吗？用什么机制？

**被处理过，但机制集中在"实例选择 / 伪标签 / 鲁棒损失"，不是在对比目标内部做软匹配。**

| 机制 | 代表工作 | 怎么处理"部分示例不相关" |
|---|---|---|
| max-over-instances（最简软匹配） | MIL-NCE（arXiv:1912.06430） | 损失对候选取 max：bag 里只要有一个实例与文本对上，梯度就成立；不相关实例自然被 max 屏蔽 |
| 关键实例引导 + 实例级对比 | DSMIL（10.1109/cvpr46437.2021.01409） | 用 max 流定位关键实例，再用它引导 bag 注意力；实例表示靠自监督对比学 |
| 伪标签 + 自步 | 迭代自步监督对比（10.1109/cvpr52729.2023.00327）、LNPL-MIL（10.1109/iccv51070.2023.01965） | 用 bag 标签迭代推断实例标签，逐步把"干净"实例纳入实例级对比 |
| 鲁棒损失/重加权 | 对称损失 MIL（10.1016/j.asoc.2025.112795） | 噪声标签下用对称损失抑制错误实例监督 |
| 硬选择/稀疏反演 | MILES（10.1109/tpami.2006.248）、关键实例检测（10.1109/icpr48806.2021.9413230） | 显式挑出 witness 实例，其余丢弃或降权 |
| bag 级对比（绕开实例） | Contrastive MIL（10.3390/cancers14235778）、SC-MIL（10.1109/wacv57701.2024.00776）、CMIL-ReID（arXiv:2402.07685） | 只对齐 bag 表示，把"部分不相关"交给聚合器吸收 |

**缺口（对我们最重要）**：
- 没有检索到把 **OT / EM 式"实例 ↔ 字段"软对应**嵌进 bag-表格 InfoNCE 的工作。经典 MIL 的 EM 思路（EM-DD，见 §5 未核实）属于前深度学习时代，未与现代对比目标结合（在我检索范围内）。
- MIL-NCE 的 max 是最接近"软匹配"的东西，但它对**整段文本**取 max，不是对**结构化字段**逐一取 max——这正好是我们能改的地方（例如每个字段一个 max/attention，得到字段级对齐）。
- 理论上，"部分不相关"在我们的设定里还有一个额外结构：**不相关是字段相关的**（价格字段对应外观/车型图，尺寸字段对应侧面图），而 MIL 里的"不相关"是标签无关的随机噪声。这一点在检索到的文献里没有被显式建模。

### Q3：有没有工作把 MIL 式 bag 与表格字段一起做对比预训练？

**没有找到。** 最接近的是以下五个，各自都缺一块：

| 最接近的工作 | 有 bag | 有表格/结构化字段 | 有对比预训练 | 缺什么 |
|---|---|---|---|---|
| Metadata Enriched Multi-Instance Contrastive Learning（10.1080/08839514.2025.2462389） | ✔ | 部分（元数据当附加输入） | ✔（多实例对比） | 目标是单模态皮肤图像表示，**不做图像-表格对齐**；元数据不是一条记录的字段表 |
| MCAT / MCAT-OT（10.1109/iccv48922.2021.00398 / 10.1109/iccv51070.2023.01942） | ✔ | ✔（基因组学向量） | ✘ | 有监督生存预测，**没有对比预训练**；属性不是"记录字段"而是组学测量 |
| MIL-NCE（arXiv:1912.06430） | ✔ | ✘ | ✔ | 配对侧是**自然语言叙述**，不是结构化表格，无法做字段级对齐 |
| TIP（10.1007/978-3-031-72633-0_27）、M5Product（10.1109/cvpr52688.2022.02057） | ✘（样本级一对一/多图但单图配对） | ✔ | ✔ | **没有 bag 概念**，多图被丢弃或样本级随机取一张 |
| Best of Both Worlds（10.1109/cvpr52729.2023.02291） | ✘ | ✔ | ✔ | 一对一，无 bag |

**所以"bag × 表格 × 对比预训练"这个交集在检索范围内是空的。** 需要注意空白有两种来源：(a) 没人这么定义样本；(b) 有人试过但没发出来/没被索引。我能核到的是 (a) 的证据（标题层面 0 命中、以及上面五篇的逐一排除），**不能**断言"技术上没人做过"。

**对我们最可操作的三个候选机制**（都能与 mean pooling 基线做干净对照，且都有文献背书）：
1. **条件聚合（MCAT 式）**：表格嵌入生成实例权重/gate（或 FiLM 式 γ/β），对 1–4 张图加权聚合——直接对标"表格调制"，新意最强。
2. **max-over-instances 的字段级版本（MIL-NCE 式）**：对每个字段（或字段组）分别取 max 相似度再合成 ITC，天然容忍无关图，且不需要额外参数。
3. **关键实例 + 实例级对比（DSMIL / 迭代自步式）**：用 bag 标签或表格字段一致性生成实例级伪监督，把"哪张图该被选中"显式学出来，注意力权重成为可评估产物。

另外两点工程上的提醒：
- 我们的 bag 只有 1–4 张图，DTFD-MIL 式"拆伪 bag"（10.1109/cvpr52688.2022.01824）不适用，别硬套；Set Transformer/TransMIL 式交互在这个规模上成本可忽略，值得作为一个消融档。
- 若数据里同一车辆/同一广告的多张图可做正样本分组，"实例级对比 + 伪标签"在 DVM-CAR 上是可行的（每个 bag 平均 5.87 张图，只是 TIP 预处理丢掉了 82.4%）。

---

## 4. 对我们写论文的直接含义（三条）

1. **不要用"attention pooling 比 mean pooling 好"当卖点**。Deep Sets 的分解定理 + mil-benchmarks 类的经验对照说明这只是一种池化选择。卖点应该是"**表格条件进入聚合路径**"（信息流变了）或"**bag 内不相关图被显式处理**"（目标函数变了）。
2. **消融的对照组要设计成三档**：mean pooling（基线）→ max/attention（纯聚合）→ 条件聚合/字段级 max（机制）。这样"新意"才有可读的分解，而不是一个笼统的提升。
3. **可解释性是免费的额外产物**：Ilse 的注意力权重、DSMIL 的关键实例、稀疏反演的关键实例检测都提供"挑了哪张图"的读数；在 DVM-CAR 上可以人工核对"选中的图是否与表格字段一致"，这是一条比分类指标更有说服力的证据。

---

## 5. 未核实 / 查不到

1. **Dietterich, Lathrop, Lozano-Pérez, "A Framework for Multiple-Instance Learning", NIPS 1997** — MIL 的奠基论文。OpenAlex 有记录但 `doi` 为 `null`，未取到 arXiv ID 或 DOI，**未核实**（仅确认标题与 1997 年存在）。
2. **Zhang & Goldman, "EM-DD: An Improved Multiple-Instance Learning Technique", NIPS 2001** — 经典 MIL 的 EM 方法。检索未命中可核验 DOI/arXiv，**未核实**，故未写入正文表格（正文只在 Q2 里作为"前深度学习时代的 EM 思路"提及）。
3. **MICLe（记忆中 arXiv:2111.00805）** — 用 OpenAlex 按标题检索不到该工作（返回的是无关的人名/街名记录），按规则**剔除，不引用**。
4. **TPMIL（记忆中 arXiv:2305.00696）** — 同上，OpenAlex 无对应记录，**剔除**。
5. **TransMIL 的 arXiv ID** — 记忆中的 `2102.04824` 是**错的**；实际核到的是 `arXiv:2106.00908`（"TransMIL: Transformer based Correlated Multiple Instance Learning for WSI Classification"）。这条记录在此，提醒后续引用别再用错号。
6. **Set Transformer 的会议信息** — arXiv abs 页（v1）未标注会议，表里按 `arXiv 2018` 写；"ICLR 2019" 属通行引用惯例，**会议版本未单独核验**。
7. **"表格条件调制 MIL 聚合"的阴性检索** — 我跑的是 OpenAlex **标题**层面检索（`"multiple instance"` × `tabular` → 0 条；× `metadata` → 3 条且无关），**标题不含关键词的工作仍可能存在**，所以这是"未找到"而非"不存在"。
8. **arXiv 官方 API 与 Semantic Scholar 在本会话不可用**（前者重定向失效、后者 429），因此"arXiv ID 有效"是通过 OpenAlex 的 `10.48550/arXiv.xxxx` DOI 记录反查标题确认的，**未逐篇打开 abs 页**（仅 MCAT 取了 CVF Open Access 摘要原文）。
