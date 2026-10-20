# 图像—表格跨模态单元级填补：从"掩码重建"到"何时该看图片"的空白地图

## 摘要

本报告调查一个很窄但很少被正面研究的任务：表格记录中**单个单元格**缺失，同时该记录附带一张**完整的**配图，如何在图片辅助下恢复该单元格。检索覆盖四个视角（表格填补方法、模态级缺失的多模态学习、图像—表格联合表示、填补可信度与评测），语料 45 篇，时间下限 2020 年。核心发现有三条。其一，表格填补方法已从迭代统计转到掩码生成，但其输入空间始终只有表格本身，"配图作为辅助证据"这一支在单元级填补里几乎是空的：现有图像—表格工作（TIP、STiL、DyMo）把不完整数据当作**训练与分类的鲁棒性问题**，评测落在下游分类指标上，而非逐字段填补误差。其二，模态级缺失的主流解法是"丢弃、重建、选择"三分法，重建一支近年转向 Mixture-of-Experts 与内专家插补；这些方法的缺失单位是**整个模态**，与本题的单元格缺失在信息结构上不同，直接搬用会在字段异质性上失效。其三，评测侧正在形成一股独立的批评力量：点误差被认为系统性地偏袒简单方法，填补的校准与选择性发布被单独提出，而多模态工作大量依赖随机模态丢弃，与真实缺失机制脱节。综合起来，本方向的空白不在"再加一个门控"，而在三个具体格子：**逐字段的图像可恢复性诊断**、**图像相关的缺失机制（image-dependent MNAR）**、以及**图像条件填补的证据归属与弃权**。

## 1. 引言

### 1.1 为什么需要这份调查

DVM 这类二手车广告数据里，图片与字段是同时采集的：一张外观照可能直接暴露车身颜色、车门数、车型级别，而对排量、首次上牌年份几乎无信息。这意味着"图片对表格的辅助价值是逐字段不均匀的"，而现有的图像—表格预训练工作（TIP、STiL、DyMo）把这一不均匀性吸收进了一个标量分类指标，从未逐字段报告"图片到底帮助了哪个字段、帮了多少"。另一方面，纯表格填补文献（HyperImpute、ReMasker、TabCSDI、扩散与 flow matching 一族）已经把表格内的条件分布刻画得很细，却系统性地没有第二个模态可用。两条成熟的线在"单元格 × 配图完整"这个交叉点上几乎是空的，而本仓库的 `fug_frozen` 实验恰好站在这个空位上，且已有一次失败记录（旧版凸组合融合使 13 个数值字段的 MAE 全部变差，[RESULTS.md](../RESULTS.md#L27)）。一次失败加一个空位，正是值得写综述的位置。

### 1.2 研究问题

- **RQ1**：当"单元格级表格缺失"与"完整配图"同时成立时，现有研究覆盖到什么程度？分类法里有哪几个格子是空的？
- **RQ2**：以"两个专家 + 逐字段门控"为代表的融合路线，在什么条件下有效、在什么条件下必然退化？已发表的证据和本项目自己的证据分别支持哪一边？
- **RQ3**：若要以 CCF-B 级贡献填上其中一格，必须补齐哪几块（评测协议、基线、可靠性、机制），每一块对应的可判定实验是什么？

### 1.3 组织方式

第 2 节说明检索方法与分类轴；第 3 节先给分类法和空位；第 4 至 7 节按分支展开；第 8 节做跨分支张力分析；第 9 节列开放问题并标注本项目已有的内部证据；第 10 节逐条回答 RQ。

## 2. 方法

### 2.1 检索能力与局限

- 工具：arXiv API（`export.arxiv.org`，按标题/摘要/作者检索）、Crossref REST API、GitHub 原始文件（上游 TIP 与相关仓库 README）、以及本仓库源码与文档的逐行阅读。
- 未使用：Web of Science、Scopus、ACM DL 与 IEEE Xplore 全文检索。因此**期刊侧覆盖弱于会议侧**，ACL Anthology 与 Springer 章节可能漏检。
- 检索为单代理串行执行，四个视角依次跑，未做并行子代理；这降低了单轮召回，代价用"引用链回填"（从已得论文的引用关系中反查）部分补偿。
- 引用核验按两级协议：先确认存在性（标题 + 作者命中 arXiv 元数据），再确认引用内容不超出摘要可支持的范围。**本报告不转述任何未在摘要中出现的具体数值**；文中出现的全部数字来自本仓库文件，可逐行核对。

### 2.2 检索视角与关键词

| 视角 | 提问 | 关键词组 |
|---|---|---|
| 表格填补主流 | 单元级缺失现在怎么做、做到什么程度 | "missing value imputation"、"masked autoencoding" + tabular、diffusion/flow matching + tabular、benchmark + imputation |
| 缺失模态多模态学习 | 整个模态缺失时业界怎么处理 | "missing modality"、"incomplete multimodal"、"modality imputation"、MoE + imputation |
| 图像—表格联合表示 | 图片与表格如何互相监督 | "tabular-image pre-training"、"multimodal contrastive" + tabular、image-tabular classification |
| 可信度与评测 | 填补结果何时可信、指标是否公平 | conformal + imputation、uncertainty + imputation、realistic missingness、selective imputation |

第二轮按第一轮返回的术语收窄（`ReMasker`、`SAITS`、`TIP`、`DyMo`、`HyperImpute`、`NeuMiss` 等作为种子做引用链回填）。

### 2.3 纳入与排除

- 纳入：以缺失值恢复为任务核心，或把缺失模态作为一等公民处理；含 2020 年以后的方法、综述与基准；统计学侧的经典结论（NeuMiss 的可识别性论证、迭代填补的强势证据）保留，因为它们是解释本项目负结果的必要背景。
- 排除：仅把填补当作数据清洗预处理步骤、未做方法讨论的应用论文；纯图像修复（image inpainting）中与表格无关的工作；无可获取元数据的条目。
- 时间范围：2020-01 至 2026-10。语料 45 篇，其中方法类 31、基准/评测类 7、综述 3、理论/识别性 4。

### 2.4 证据类型

| 证据类型 | 含义 | 可信度判断 |
|---|---|---|
| 基准表上的点误差对比 | 在公开数据集上报告 RMSE/MAE 或下游指标 | 中；受掩码协议与划分方式强烈影响 |
| 分布层面的判据 | 用分布距离、Imputation Score 等衡量整体分布保真 | 中高；对分布假设敏感 |
| 压力测试与分层评测 | 按机制、缺失率、gap 长度分层报告 | 高；能暴露平均值掩盖的失效 |
| 可识别性/界（bound）证明 | 在给定假设下证明可恢复或给出误差界 | 高，但依赖假设是否被现实满足 |
| 单数据集工程结论 | 单一数据集上的消融或负结果 | 低到中；价值在于提出假设，不足以定论 |

## 3. 分类法与空格

两个轴。**轴一：缺失发生在哪一层**——(a) 单元格级（同一模态内部若干字段缺失）；(b) 模态级（整张图或整张表缺失）。**轴二：应对策略**——(i) 重建；(ii) 丢弃/掩码；(iii) 选择/路由；(iv) 融合（保留多路预测并按输入决定权重）。评测对象另作第三维：重建误差、下游效用、可靠性（区间/校准/弃权）。

| | 重建 | 丢弃/掩码 | 选择/路由 | 融合 |
|---|---|---|---|---|
| **单元格级** | 覆盖密集：[6][7][9][10][36][24] | 部分：[8]（不填补直接建模） | **空** | **空**（本项目是唯一候选，未发表） |
| **模态级** | 密集：[16][17][19][45] | 密集：[5] 综述内的早期做法 | 少量：[4] | 少量：[21][42] |

对比之下，两个空位很显眼：单元格级缺失下的"选择/路由"与"融合"两格几乎无人占据；而模态级的对应两格已经拥挤。**这说明研究空白不是"门控不够多"，而是"单元格级缺失的选择问题没有被形式化"**。判定格是否真空的检索证据：以 "image" AND "tabular" AND "imputation" AND "benchmark" 检索仅返回 6 条，无一以逐字段填补误差为评测对象；以 "cross-modal" AND "imputation" 返回 35 条，全部落在整模态缺失或表示补齐上。

跨越轴线的关键 straddler 有两个，正好是最有信息量的两篇。[4]（DyMo）在推理期按样本选择哪些恢复模态参与融合，其单位是模态而非单元格，但它已经把"丢弃还是恢复"这个二难写清楚了；[24]（Diff-Joint）则主张有些缺失是**有意义的缺失**，不该被填补，把"是否需要恢复"本身变成待推断量。这两篇合起来，为"单元格级的选择"提供了理论合法性，却没有给出单元格级的实现。

## 4. 分支一：单元格级表格填补的重建路线

这一支的共识是"把缺失位置当被遮掩的监督信号"，分歧在条件分布怎么建模。

迭代与树模型一侧的证据比深度学习一侧更稳。[7] 用逐列模型自动选择把迭代填补做到了可配置、可扩展，并在综合实验里为迭代范式辩护；[11] 的系统基准把评测从点误差推到分布预测（Imputation Score），并在真实缺失机制下仍得出迭代方法占优的结论，其中 `mice` 相关实现最强。这与"深度生成模型更好"的流行印象相反。[9] 用条件 score-based 扩散做表格填补，明确指出类别变量的编码方式（one-hot / analog bits / tokenization）对结果影响很大，这实际上承认了混合类型是这一支的主要难点；[36] 进一步给出 flow matching 在缺失数据下的理论修正，说明只有当完成样本来自真实的条件后验时，缺失数据目标才等价于完整数据目标，否则会引入可界定的偏差。这两篇放在一起读，得到一个对本题直接有用的判断：**生成式方法的收益依赖"缺失机制已知或被正确建模"，而在机制未知时，迭代方法反而更稳**。

掩码自编码一侧的代表是 [6]：在自然缺失之外再随机遮蔽一批值，用重建这批值来训练，作者声称并论证其倾向于学到缺失无关的表征，且优势随缺失率上升而扩大。这一结论与 [23] 的相反证据构成值得注意的张力：[23] 在 14 个分类任务上系统评测"掩码—恢复"式自监督预训练，发现它对**本身缺失率高的数据集反而常常有害**，并明确检验了"填补目标必然有利于原生缺失数据"这一假设，结论是不成立；同时其预训练模型在测试期注入缺失时平均表现更好，但差异在多重比较校正后不显著。两篇的差异可归因于任务（填补保真 vs 下游分类）与缺失率分布，但 [23] 的方法（显式检验并做多重比较校正）在 CCF-B 评审眼里权重更高。**据此，任何"我们的预训练目标天然适合缺失数据"的论证都必须自带校正后显著的对照，否则很容易被同一条证据链打回。**

图结构与不填补两支作为对照。[29] 与 [30] 把表格转成二部图，用样本间相似性做差异化消息传递；[28] 用潜图自动生成摆脱预定义相似度，解决可扩展性。[8] 则完全拒绝填补，直接从最优预测子的 Neumann 级数展开导出乘缺失指示子的非线性结构，并证明其对包括自遮掩 MNAR 在内的机制鲁棒。**这一支给本题的启示是方向性的**：如果最终目标是高质量的单点估计，填补后再预测有两步误差；但本题的目标恰恰是填补值本身，所以 [8] 的路线只能作为**上界参考**，不能作为解法。

表格基础模型一侧出现两条新路线。[26] 主张用"数据语言模型"直接在原始单元格上建模，报告其在缺失值重建上优于经典统计方法与前沿语言模型；[27] 的 LimiX 把结构化数据视为"变量与缺失性的联合分布"，用查询式条件预测统一分类、回归、填补与生成。两者都宣称单元级填补，且都强调对缺失性本身建模——这与 [24] 的"有意义缺失"、[8] 的缺失指示子乘法在思想上收敛。**该支的空格因此很具体：它们都没有第二个模态。**

## 5. 分支二：模态级缺失的丢弃—重建—选择三难

[5] 的综述把这一支的组织方式定为"训练期缺失 vs 测试期缺失、整模态 vs 部分缺失"，并指出多数方法假设缺失只发生在测试期而训练数据完整，这与现实不符。

丢弃一侧的做法是用掩码注意力把缺失 token 排除出信息聚合与梯度传播。[42] 在视觉—表格临床场景中系统压力测试两侧缺失率，配合模态 dropout 正则，报告了更平滑的性能退化；其与 [41] 的对比很有意思：[41] 干脆放弃填补，把表格属性编码为 prompt 条件，声明可以接受任意数量与任意缺失的表格输入；[42] 则保留中间融合并显式排除缺失 token。两者对"缺失是否需要被显式建模"给出了相反答案，条件差异在于任务（多标签 14 项发现 vs 全身 MRI 五任务分类）与缺失来源（随机丢弃 vs 结构化缺项）。**对本题而言，[41] 是一个必须处理的竞争基线：如果 prompt 条件化就能吃掉缺失，那么显式填补的必要性就需要单独论证。**

重建一侧近年被 MoE 接管。[17] 的分析是这一支目前最锋利的一篇：它指出按缺失模式路由到专用专家会随模态数指数级膨胀，而从多专家表示中插补又需要昂贵检索；随后给出"路由诱导的专家条件邻域比全局表示空间更紧，因而内专家聚合有更紧的最坏情况重建界"的论证，并据此设计两阶段内专家插补。这条论证把 MoE 从"工程堆料"抬成了"有界性来源"，是很值得借用的写法。[19] 走信息论路线，把多模态知识分解为一致性与互补性，分别用跨模态可预测性与条件熵来约束，再做一个可学习重加权做融合；[16] 则完全不训练任务侧，只在冻结编码器上做部分模态距离度量与贪心插补，与本项目"冻结 TIP + 轻量头"的架构选择同源，但单位仍是模态。**这一支的共同局限是所有方法都在做整模态；把它们迁移到单元格级会遇到一个结构性困难：单元格之间不是独立同分布的"模态槽"，17 个字段的类型、基数、语义尺度都不同，一个共享路由 MLP 必须同时学会"这是颜色字段"和"这个样本缺得多"。**

路由一支目前只有 [4]。[4] 的贡献是把"丢弃还是恢复"从架构选择变成推理期决策：用任务损失作为任务相关信息的可计算代理，为每个测试样本选择参与融合的恢复模态集合。它明确提出了 discard-imputation dilemma，这几乎是本题要回答的同一个问题的模态级版本。**因此本题若只做"学习一个融合系数"，在概念上就被 [4] 先占了位置；必须把决策粒度下沉到字段，并给出 [4] 没有的东西（逐字段可恢复性、证据归属、单元格级弃权）。**

## 6. 分支三：图像—表格联合表示与不对称不完整

[2] 是把图像—表格对比预训练做成范式的第一篇：SimCLR 与 SCARF 结合，用 UK Biobank 与 DVM 验证，并有一个对本题极有用的观察——形态学表格特征（尺寸、形状）在对比学习中被赋予超额重要性。这暗示图像与"可由外观推断"的字段之间存在天然对齐通道，而该通道正是本题假设的物理基础。其后续 [39] 把 3D+T 心脏影像与患者表格融合成统一表征，[3] 则处理半监督下的模态信息鸿沟，用解耦对比一致性区分共享与模态特有信息。三条工作合起来的路线是明确的：**先对齐、再融合、最后在下游任务上验证**；没有一条把"恢复表格字段"本身当作目标。

真正把不完整表格当一等公民的是 [1]（TIP）。它用掩码表格重建 + 图像—表格匹配 + 对比三目标预训练，配一个为不完整异构表格设计的编码器：缺席字段替换为专用 MSK token，且在注意力中屏蔽其作为 key 的非对角连接。这个掩码规则很关键，它是"缺失字段不污染其他字段表示"的具体实现，本仓库 [models/blocks.py](../../models/blocks.py#L142-L149) 忠实保留了它。但 TIP 的评测全部落在下游分类（DVM 车型预测、心脏疾病分类），**逐字段填补误差从未被报告**。这就是 RQ1 的核心答案：在图像辅助的单元级填补上，公开证据只有"预训练目标里含重建项"，没有"作为填补方法被评测过"。

[4] 与 [22] 代表了这条线的当代形态。[22] 指出图像与表格在语义粒度与分布上差异极大，只用全局 token 平均做对齐只能捕捉粗粒度的跨模态一致性，于是转向细粒度原型学习与原型级解耦对齐。这与 [17] 的"专家条件邻域更紧"在直觉上同构：**都是把粗粒度的全局对齐替换成更局部、更同质的对齐单元**。对本题的直接推论：逐字段填补本身就是一个"局部对齐"问题，字段就是天然的局部单元，因此细粒度原型/邻域的思路可以直接下移到字段级，而不必整篇另起炉灶。

[40] 提供了一个跨域参照：在 CTR 预测里做 ID 侧与语言模型侧的细粒度特征级对齐，用联合掩码表格/语言建模让一侧的被掩字段借助另一侧恢复。其"被掩数据必须借助另一模态恢复"的设定与本题几乎同构，差别在于另一模态是文本而非图像，且任务是点击率而非填补。**这条引用在动机段里非常好用：它证明"跨模态互相恢复掩码字段"是被接受的训练范式，同时证明还没有人在图像侧、以填补误差为指标做它。**

## 7. 分支四：填补的可信度

这一支是近两年增长最快、也最容易被忽略的一块。

基准与压力测试侧：[13] 在 World Bank 的合成国家数据上建了 50 万样本、19 特征、覆盖 MCAR/MAR/MNAR 与 10%–50% 缺失率的填补基准，动机是真实社会经济数据不可公开；[11] 主张用分布预测而非点误差，并在真实缺失机制上复评；[25] 提出 Stationarity Bias，论证均匀随机掩码会让评测按"体制流行度"加权，从而使简单方法在平稳区间看起来最优，而在瞬变区间出现"低 RMSE 掩盖形状破坏"的假象，并据此提出分层压力测试；[33] 与 [34] 则在生理信号上分别给出"按 gap 长度与机制分层"与"从训练数据挖掘连续缺失段模板并保留共缺失结构"的评测协议，[34] 明确批评现有多模态生理基准的随机点留出协议错误地假设特征间与时间上的缺失独立。**这四篇合起来对本题构成一条硬约束：本项目当前使用全局 MCAR 0.5、单一 seed、单 split 的协议（[configs/dvm.yaml](../../configs/dvm.yaml#L91-L100)），在 2026 年的评审标准下属于"会被要求重做"的档次。**

不确定性与选择性发布侧：[15] 系统比较三类填补方法的三种不确定性估计路径，用校准曲线与 ECE 评估，结论是**准确性与校准经常错位**，高重建精度的模型不一定给出可靠不确定性；[14]（KDD 2026）更进一步，把"哪些填补值可以放行"做成带 FDR 控制的选择性发布问题，用事件图 + 双关系 GNN 加辅助掩码重建，再把代理风险分数转成 conformal p 值并用 BH 控制错误发现率；[43] 处理协变量缺失下 conformal 的覆盖率失效，提出"先填补—加掩码—再校正"的框架，给出边际覆盖与掩码条件有效性；[21] 则在模态级做证据融合，用 Dempster-Shafer 合并不存在模态的空证据，再用以模态存在掩码为键的 Mondrian conformal 给出每个模态子集的覆盖保证。**三篇放在一起读，得到一个对本题有利的判断：单元格级 + 第二模态条件的 conformal，是一个既有方法论支撑、又没有被人占据的位置；难点在于把"图像条件"写进分组键，否则条件覆盖会退化。**

机制侧也有值得借的度量工具。[32] 把 Heckman 选择模型搬到深度不确定性上，论证在选择不可忽略（selection on unobservables）时，重要性加权在结构上无能为力，且给出"无工具变量时修正会退化"的诚实曲线；[37] 在星系测光红移上报告了相反方向的重要发现：通用填补模型对 MCAR/MAR 有效，但对由探测极限造成的 MNAR **有害**，因为统计模型捕捉不到"未探测"本身的物理信息，并主张把随机缺失与物理非探测分开建模。**这两条共同支撑本题第二个空位：当缺失与否和图像内容相关时（例如车损照片更可能缺车门数字段），现有 MCAR 训练与评测都会系统性高估能力。**

## 8. 综合讨论

四条分支放在一起，浮现出三个跨分支张力，每一个都可以直接转成一篇论文的立论。

**张力一：填补"更多"与"更少"的方向相反。** 分支一与分支二的主流是"尽可能恢复"，分支四的主流是"只放行可信的部分"，[24] 甚至主张有些缺失本就不该被填补。两者不是程度差异而是目标差异：前者优化平均保真，后者优化风险控制。本项目的 `fug_frozen` 站在前者，而其旧结果（融合使数值字段全部变差）恰好说明前者的收益并不稳。**若把目标从"更准"改成"在可信时更准"，负结果就变成了动机而不是污点。**

**张力二：第二模态既是信息也是捷径。** 分支三的全部工作都假设辅助模态提供互补信息，但没有任何一篇检查"辅助模态是否直接把答案抄了过来"。在图像—表格场景里这个风险是实质性的：车身颜色、车门数、车身类型都可以从照片直接读出，而排量、上牌年份不能。**这意味着在该任务上报告的总体增益，可能大部分来自少数"看图即得"的字段，而非模型学会了跨模态推理。** 这是本方向最像"房间里的大象"的问题，也是评审最容易接受的新问题设定：它不是"我们做得更好"，而是"这个指标一直在被一个未测量的通道污染"。

**张力三：融合的自由度与可识别性不匹配。** 分支二的 [17] 用邻域紧致性给 MoE 插补找依据，分支一的 [8] 用可识别性论证说明不填补也能一致，分支四的 [15] 说明准确性与校准错位。三者共同指向一点：**在两专家融合里，系数 β 的可学习信号只来自输入特征，而最优 β 依赖真值；这是一个典型的"用可观测代理去预测不可观测最优值"的问题，其收益必须由一个偏差—方差判据来裁定，而不是由架构自由度来裁定。** 本仓库已经写下了逐单元梯度 ∂L/∂β = 2(a−b)(b+β(a−b)−y)（[docs/CODE_GUIDE.md](../CODE_GUIDE.md#L74-L78)），却没有把它推成判据。这是一处现成的、几乎零成本的补强点。

## 9. 开放问题

**G1（空位，最硬）：图像辅助的单元级填补没有基准，也没有逐字段报告。** 检索证据：`image AND tabular AND imputation AND benchmark` 仅 6 条命中且无一逐字段评测；TIP 的三个目标里含重建，但论文与仓库都以分类指标收尾。可判定实验：在 DVM 上按字段报告 MAE/Macro-F1，同时报告"仅表格"与"表格 + 图"两条线，以及图像置零/打乱两个消融。

**G2：逐字段的图像可恢复性没有被定义或测量。** 现有工作只报告总体增益，[2] 只顺带指出形态学特征在对比学习里更重要。可判定实验：对每个字段计算"图像条件熵下降量"或"图像置换后的性能落差"，得到一张字段 × 可恢复性的表；该表应能预测融合增益的符号。

**G3：图像相关的缺失机制（image-dependent MNAR）未被形式化。** [37] 证明了物理非探测被通用填补模型误处理，[32] 证明了选择不可忽略时加权无效，但两者都不涉及"缺失与否由图像内容决定"。可判定实验：构造 p(missing | image) 的合成机制（例如按照片亮度或车损程度提高缺失率），比较 MCAR 训练的模型在该机制下的偏差方向与幅度。

**G4：单元级的弃权与选择性发布没有被做到字段粒度。** [14] 做到事件级、[21] 做到模态子集级、[43] 做到协变量缺失下的掩码条件覆盖，**单元格 × 第二模态条件**这一格是空的。可判定实验：在固定风险阈值下比较放行比例与错误率曲线，检查覆盖是否在"图像信息量高/低"两个子群上同时成立。

**G5：融合增益缺少可预先计算、无需真值的判据。** 分支二的 [17] 用界来论证，但那是架构层的；缺一个"给定验证集，能否在部署前预测这次融合会不会有用"的判据。可判定实验：用验证集估计偏差项与方差项，预测测试集逐字段增益的符号，报告符号预测准确率。

**G6：跨字段异质性的共享门控是瓶颈。** 17 个字段共享一个门控 MLP（[models/imputer.py](../../models/imputer.py#L36-L38)），而字段的类型、基数、与图像的对齐强度差异极大；[22] 与 [17] 都在用"更局部的单元"换更好的对齐，但没人以字段为单位做这件事。

**G7：本项目的评测协议本身构成一个可发表的方法论问题。** 当前预处理把 17 个字段全非缺失的行留下（[prepare.py](../../prepare.py#L141-L145)），因此 `observed` 恒为真、自然缺失恒为空（[data/dvm.py](../../data/dvm.py#L152)）；评测只用 MCAR 0.5、单一 seed 2024、val split。**这意味着仓库名字里的"incomplete data"在评测阶段实际上消失了**——被评测的是"完整数据上人工挖洞"。这与 [5] 批评的"训练完整、测试缺失"是同一类问题，只是更极端。把它修好本身就是一个基准贡献。

## 10. 结论

**RQ1（覆盖程度与空位）**：覆盖是不对称的。单元格级填补在**表格内**已经饱和（迭代、掩码自编码、扩散、flow matching、图结构、不填补建模六条路线齐备），但加上"配图完整"这一条件后，公开工作只剩 TIP 一支，且其评测不含逐字段填补误差；模态级缺失的处理已饱和到 MoE 化的程度，但其单位与本题不同。分类法里真正空的是**单元格级 × 选择/融合**两格，以及"逐字段可恢复性"这一贯穿性维度。

**RQ2（融合路线何时有效）**：已发表证据支持的是条件性结论，而非普适结论。[17] 说明只有当"专家条件邻域比全局更紧"时，专家聚合才有更紧的重建界；[4] 说明"丢弃还是恢复"本身应作为逐样本决策；[23] 则给出反向证据，说明掩码式预训练在原生高缺失数据上可能有害。本项目的内部证据（旧版凸组合使 13 个数值字段 MAE 全部变差、类别指标仅微增，[RESULTS.md](../RESULTS.md#L27-L28)）与 [23] 的方向一致：**当一个专家显著弱于另一个时，把两者按学习到的系数融合，其期望收益很小，而系数估计的方差会把它吃掉。这也提示新版把系数范围从 [0,1] 放宽到 (−2,2) 未必能自动解决问题——放大表达范围同时放大了方差。**这是机制推断，不是观测结论：新版 FUG 尚未训练，`fug_signed_v1` 下没有任何结果**（见 [new-version-test-plan.md](new-version-test-plan.md)）。** 因此有效条件是明确的：只有当（a）弱专家在部分字段上系统性更强、（b）这种优势可以从可见输入被识别出来时，融合才成立；两者缺一，退化为 β→0 即 TIP。

**RQ3（补齐哪几块）**：四块，按依赖顺序。（1）**协议**：保留自然缺失、按车型划分而非按样本划分（否则同一车型跨 split 会让门控学到"看车型记字段"）、多机制多缺失率多 seed、报告校正后的显著性。（2）**基线**：迭代填补（mice/HyperImpute）、掩码自编码（ReMasker）、生成式（TabCSDI/flow matching）、不填补（NeuMiss）、表格基础模型（LimiX）、以及 TIP 微调与 prompt 条件化（[41] 一类）——缺任何一个，都会被 F3 打回。（3）**可靠性**：逐字段弃权与条件覆盖。（4）**机制**：把偏差—方差判据写出来，用它替代"再加一个门控"的叙事。四块的可判定实验已分别写在 G1、G5、G4、G7 中。

**本综述自身的贡献**是三条判断而非一份清单：其一，本方向的空白不在方法层而在**评测单位**层——把评测单位从"任务指标"下沉到"逐字段填补误差"，半年内无人占据的格子会立刻出现；其二，"第二模态既提供信息也提供捷径"是本方向唯一能撑起 New Problem 定位的观察，且它已经被现有数据间接支持（旧版融合的增益几乎全部来自类别字段，而类别字段正是最可能被照片直接读出的字段，[RESULTS.md](../RESULTS.md#L35-L46)）；其三，迭代统计方法在真实缺失机制下仍然强，这一结论在本项目里被自己忽略了一次，重蹈它的代价是再做一次无效的架构加法。

## 参考文献

[1] S. Du, S. Zheng, Y. Wang, W. Bai, D. P. O'Regan, C. Qin, "TIP: Tabular-Image Pre-training for Multimodal Classification with Incomplete Data," ECCV, 2024. arXiv:2407.07582.

[2] P. Hager, M. J. Menten, D. Rueckert, "Best of Both Worlds: Multimodal Contrastive Learning with Tabular and Imaging Data," CVPR, 2023. arXiv:2303.14080.

[3] S. Du, X. Luo, D. P. O'Regan, C. Qin, "STiL: Semi-supervised Tabular-Image Learning for Comprehensive Task-Relevant Information Exploration in Multimodal Classification," CVPR, 2025. arXiv:2503.06277.

[4] S. Du, X. Luo, D. P. O'Regan, C. Qin, "Inference-Time Dynamic Modality Selection for Incomplete Multimodal Classification," ICLR, 2026. arXiv:2601.22853.

[5] R. Wu, H. Wang, H.-T. Chen, G. Carneiro, "Deep Multimodal Learning with Missing Modality: A Survey," TMLR, 2024. arXiv:2409.07825.

[6] T. Du, L. Melis, T. Wang, "ReMasker: Imputing Tabular Data with Masked Autoencoding," arXiv:2309.13793, 2023.

[7] D. Jarrett, B. Cebere, T. Liu, A. Curth, M. van der Schaar, "HyperImpute: Generalized Iterative Imputation with Automatic Model Selection," ICML, 2022.

[8] M. Le Morvan, J. Josse, T. Moreau, E. Scornet, G. Varoquaux, "NeuMiss networks: differentiable programming for supervised learning with missing values," NeurIPS, 2020.

[9] S. Zheng, N. Charoenphakdee, "Diffusion models for missing value imputation in tabular data," NeurIPS Table Representation Learning Workshop, 2022. arXiv:2210.17128.

[10] W. Du, D. Cote, Y. Liu, "SAITS: Self-Attention-based Imputation for Time Series," Expert Systems with Applications, 2023.

[11] K. Grzesiak, C. Muller, J. Josse, J. Näf, "Do we Need Dozens of Methods for Real World Missing Value Imputation?" arXiv:2511.04833, 2025.

[12] Z. Li, Q. Huang, L. Yang, J. Shi, Z. Yang, N. van Stein, T. Bäck, M. van Leeuwen, "Diffusion and Flow Matching Models for Tabular Data: A Survey," arXiv:2502.17119, 2025.

[13] S. Sun, D. A. Selby, Y. Huang, S. Vollmer, S. Flaxman, A. Calinescu, "IMAGIC-500: IMputation benchmark on A Generative Imaginary Country," arXiv:2506.08844, 2025.

[14] X. He, M. Ai, J. Wang, C. B. Cook, J. He, "SafeImpute: Reliable Clinical Data Imputation via Conformal Selection," KDD, 2026.

[15] Z. T. Hossain, M. Milani, "Beyond Accuracy: An Empirical Study of Uncertainty Estimation in Imputation," IEEE BigData, 2025.

[16] H. Ismkhan, H. Bouchahcia, "Unsupervised Learning for Missing Modalities in Multimodal Learning," arXiv:2606.15743, 2026.

[17] L. N. Zheng, J. Liu, W. Liang, W. E. Zhang, W. Chen, L. Yue, "TWIN-MoE: Two-stage Intra-Expert Imputation Network for Incomplete Multimodal Learning," arXiv:2610.24014, 2026.

[18] Y. Wang, H. Peng, S. Wang, H. Du, C. Liu, J. Wu, G. Wu, "STAMImputer: Spatio-Temporal Attention MoE for Traffic Data Imputation," IJCAI, 2025.

[19] Y. Shou, T. Meng, W. Ai, K. Li, "C2MOE: Consistency and Complementarity-guided Mixture of Experts for Incomplete Multimodal Emotion Learning," arXiv:2608.04013, 2026.

[20] B. Zheng, Y. Chen, Z. Xiong, S. Fang, P. He, Y. Yang, S. Guo, "MaskTab: Scalable Masked Tabular Pretraining with Scaling Laws and Distillation for Industrial Classification," arXiv:2605.11408, 2026.

[21] A. Moayedikia, "Conformal Fusion Under Missing Modalities," arXiv:2608.07183, 2026.

[22] F. Zhou, J. Xie, Z. Gao, Q. Yu, F. Wang, Y. Fan, J. Li, Z. Jiang, Y. Zhao, Y. Meng, H. Zhao, G. Y. H. Lip, Y. Zheng, "Disentangled Fine-Grained Prototype Learning for Incomplete Image-Tabular Classification," arXiv:2606.05455, 2026.

[23] S. Mazrouei, "When Does Self-Supervised Pretraining Help Tabular Models? A Study of Label Scarcity and Missing Data," arXiv:2608.24381, 2026.

[24] L. Zhang, Y. Ouyang, W. Li, S. Zhu, G. Cheng, L. Xie, "Learning What Not to Impute: An Uncertainty-Aware Diffusion Framework for Meaningful Missingness," arXiv:2606.05073, 2026.

[25] A. Dolatpour Fathkouhi, A. Namazi, H. Shakeri, "The Stationarity Bias: Stratified Stress-Testing for Time-Series Imputation in Regulated Dynamical Systems," arXiv:2602.15637, 2026.

[26] E. Erol, G. Pezzoli, O. C. Kelahmet, "Data Language Models: A New Foundation Model Class for Tabular Data," arXiv:2605.06290, 2026.

[27] X. Zhang, G. Ren, H. Yu, H. Yuan, H. Wang, et al., "LimiX: Unleashing Structured-Data Modeling Capability for Generalist Intelligence," arXiv:2509.03505, 2025.

[28] L. Telyatnikov, S. Scardapane, "EGG-GAE: scalable graph neural networks for tabular data imputation," arXiv:2210.10446, 2022.

[29] J. Zhong, W. Ye, N. Gui, "Data Imputation with Iterative Graph Reconstruction," AAAI, 2023.

[30] Z. Zhang, H. Zhu, Z. Chen, Y. Zhang, H. Shu, "Enhancing Missing Data Imputation through Combined Bipartite Graph and Complete Directed Graph," arXiv:2411.04907, 2024.

[31] H. Phan, T. T. Nguyen, M. N. Dinh, N.-Q. Tran, "Raw-Routed Mixture of Adapters: A Causal Intervention for Routing Collapse in Time Series Foundation Models," NeurIPS, 2026.

[32] G. L. Howe, "Heckman-Corrected Epistemic Uncertainty: Selection on Unobservables Defeats Importance Weighting," arXiv:2607.05806, 2026.

[33] Y.-C. Huang, H. Zhang, N. Konz, T. Chen, "Curriculum-Aware Interpolate-then-Refine: Learned Physiological Time-Series Imputation under Realistic Missingness," arXiv:2608.21207, 2026.

[34] S. Goodman, R. D. Nzoyem, L. Junges, P. Kissack, Y. Qureshi, A. Brigden, J. Clark, N. Keshtmand, "Evaluating Deep Multivariate Imputation Models on Wearable Device Data," arXiv:2608.24436, 2026.

[35] Y. Khadem Charvadeh, G. Y. Yi, M. Gönen, P. Faroughi, "A Deep Latent Variable Framework for Jointly Modeling Missingness, Measurement Error, and Heterogeneity," arXiv:2608.30040, 2026.

[36] F. N. Khan, N. Z. Nahim, P. Ju, "Flow Matching with Missing Data," arXiv:2607.28698, 2026.

[37] L. Wang, Z. Chen, Z. Luo, L. Fu, Z. Fan, et al., "Comparative analysis of missing data imputation methods for CSST survey: Impact on photometric redshift estimation performance," Astronomy & Astrophysics, 2026. arXiv:2605.13219.

[38] Y. Ke, X. Huang, O. Coddington, Y. Chen, "Matrix Factorization-Based Solar Spectral Irradiance Missing Data Imputation with Uncertainty Quantification," arXiv:2508.04074, 2025.

[39] Y. Zhang, P. Hager, C. Liu, S. Shit, C. Chen, D. Rueckert, J. Pan, "Towards Cardiac MRI Foundation Models: Comprehensive Visual-Tabular Representations for Whole-Heart Assessment and Beyond," Medical Image Analysis, 2025. arXiv:2504.13037.

[40] H. Wang, J. Lin, X. Li, B. Chen, C. Zhu, R. Tang, W. Zhang, Y. Yu, "FLIP: Fine-grained Alignment between ID-based Models and Pretrained Language Models for CTR Prediction," RecSys, 2024.

[41] L. Daza, M. Hasny, C. González, J. A. Schnabel, "Whole-Body MRI Classification via Prompt-Based Clinical Conditioning," arXiv:2608.30824, 2026.

[42] C. M. Caruso, V. Guarrasi, P. Soda, "Resilient Vision-Tabular Multimodal Learning under Modality Missingness," arXiv:2605.12031, 2026.

[43] J. Fan, J. Park, T. P. T. Vo, N. Brunel, "Weighted Conformal Prediction Provides Adaptive and Valid Mask-Conditional Coverage for General Missing Data Mechanisms," arXiv:2512.14221, 2025.

[44] L. N. Zheng, W. E. Zhang, O. Maennel, L. Yue, W. Chen, "Tackling Multimodal Learning Challenges with Mixture-of-Expert: A Survey," IJCAI, 2026. arXiv:2605.27431.

[45] Z. Chen, M. Zhang, J. Xing, X. Li, X. Wu, R.-H. Li, G. Wang, "PRISM: Topology-Aware Cross-Modal Imputation for Modality-Deficient Federated Graph Learning," arXiv:2606.09301, 2026.
