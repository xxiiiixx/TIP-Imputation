# 一表多图：TIP 为什么只用一张图，以及怎么把多图用起来

写于分支 `research/one-table-multi-image`（基于 `main@8cdad64`）。所有代码断言都带文件行号，所有文献断言都带链接。

## 0. 结论先行

1. **原来的假设被推翻了**。官方 DVM 预处理对 `Adv_ID` **无条件去重**（`drop_duplicates(subset=['Adv_ID'])` 在 cell 内零缩进，两条分支都执行），最终 176,414 条样本、每条一图一表（40/10/50）；`Image_table` 里 1,451,784 张图像因此只用掉 176,414 张，**约 88% 未被使用**。UKBB 一侧同样是 `k=1`（每名受试者一个 `sa_es_ed_mm.npy`，3 个通道 = 同一中间 z 层在 ED/中间相位/ES 三个时相的堆叠）。所以"同记录多图互为负样本"在官方训练里**精确等于 0**，不能作为论文卖点。更正记录见 [findings/pairing-evidence.md](findings/pairing-evidence.md) 第 6 节。
2. **真正的问题换了个位置，但更实**：`k=1` 不是数据本身的属性（DVM 平均 **5.87** 图/广告，247,236 个唯一 `Adv_ID` 对应 1,451,784 张图），而是**目标函数逼出来的**——官方 `CLIPLoss` 的标签恒为 `torch.arange(len(out0))`，`training_step` 传进去的行标签根本没有被使用（第三个形参名叫 `indices`）。也就是说：TIP 只能表达"一条记录 ↔ 一张图"，于是它把多出来的图扔掉。官方仓库里虽自带 k-positive/SupCon/remove-FN 的损失实现，却只接在 SimCLR 对比路径上，没接到表格-图像 ITC。**"图像-表格预训练如何利用一条记录的多张图"这一步从未被测试。**
3. **文献上没有现成答案，但两条路线已经分立**（第 3 节）：医学多视角一侧，ViTa（MedIA 2025）走"切片池化 + 行级 InfoNCE"，MaMA（IPMI 2025）走"同检查的多视角互为正样本"（EMBED bACC 39.75 vs MM-MIL 35.11）；通用一侧 SupCon/MIL-NCE/NNCLR/FNC 等方法成熟。**没有一篇在表格-图像预训练里把"同一条记录的多张图"当作正样本集合**，也没有一篇比较过"先聚合再一对一"与"多正样本"在表格模态上的差别。
4. **值不值得做取决于 k 与采样方式**（第 2 节）：`k=1` 时效应恒为 0；`k>1` 时按逐行 iid 采样，成对层面的碰撞率是 `(k−1)/(N−1)`，anchor 层面是 `(k−1)·255/(N−1)`。要测出差异，必须选 `k` 大且簇大小已知的数据集（CAMELYON17 每人 5 张、PASTIS 每条 38–61 帧、ABO 2.70 图/商品），或自己把 DVM 的去重去掉（此时均值 5.87、分布未知，只能当均值用）。
5. **落地成本不低，但比重写模型低**：数据侧三处（去掉去重、放开 `validate="one_to_one"`、样本键换成 `(Adv_ID, Image_name)`）+ 损失侧一处（改标签构造或换 k-positive 损失）。原始 DVM 图像在服务器 `/backup01/caiwang/DVM`，本地无数据、无法先跑通端到端。

## 1. 事实链：一条假设怎么被推翻的

四条可核事实（细节见 [findings/pairing-evidence.md](findings/pairing-evidence.md)、[findings/images-per-record.md](findings/images-per-record.md)）：

| 事实 | 证据位置 | 数值 |
|---|---|---|
| DVM 图库本身是一广告多图 | 官方 notebook 执行输出：`Image_table` 行数与非唯一索引上界 | 1,451,784 张 / 247,236 个唯一 `Adv_ID` = **5.87 图/广告**（另有 21,019 个广告完全无图） |
| 官方预处理丢弃多余视角 | `data/create_dvm_dataset.ipynb` cell 5：`drop_duplicates(subset=['Adv_ID'], inplace=True)`，零缩进、无条件 | 去重后方可 `assert data_df["Adv_ID"].is_unique` 通过（cell 7） |
| 最终训练样本是一图一表 | notebook 尾部输出 `176,414` 行；划分 70,565 / 17,642 / 88,207 | 40/10/50；**被丢弃约 1,275,370 张图（88%）** |
| 对比目标只能表达一对一 | 官方 `utils/clip_loss.py`：`labels = torch.arange(len(out0), device=out0.device)`；`TipModel3Loss` 传入的第三个参数未被函数体引用 | 本地 `models/losses.py:10` 同构 |

再补一条文字证据：论文正文只写 "We obtain 176,414 image-tabular pairs"，全文检索 `viewpoint`/`front` 均无命中——**它没有说明这 176,414 是怎么从 1,451,784 张图里挑出来的**，也就没有讨论过"同一条广告还有别的视角图"这件事。

关键是最后两行的**因果关系**：不是"数据本来一图一表"，而是"目标函数只能一对一，所以数据被压成一图一表"。`_all_views` 这个后缀容易被误读成"一广告多行"——它其实只表示"不限制 `Predicted_viewpoint==0`"。我第一版报告（以及 `pairing-evidence.md` 初稿）就把这个后缀当成了样本粒度的证据，并用 `assert` 的"不自洽"去解释它；`repr` 逐行核对缩进后这个解释被推翻。

## 2. 量级：什么条件下才有可测信号

| 量 | 值 | 说明 |
|---|---|---|
| DVM 平均图/广告 | 5.87（上界性质，分母是 247,236 个唯一 `Adv_ID`；21,019 个广告无图） | 只知道均值，**簇大小分布未知**（`Image_table` 的分布拿不到，见下） |
| TIP 实际使用 | 176,414 条，`k=1` | 40/10/50 切分是行级切分，不能反推每记录图数 |
| 官方 DVM 训练集记录数 N | 70,565 | 训练 split |
| 假负样本比例（成对层面，逐行 iid 采样） | `(k−1)/(N−1)`：k=2/3/5 → **0.00142% / 0.00283% / 0.00567%** | batch=256、N=70,565 |
| 假负样本比例（anchor 层面） | `(k−1)·255/(N−1)`：k=2 → 0.361%，k=5 → 1.445% | 每个 anchor 的 255 个负样本里期望有多少同组 |
| 常见误用的公式 | `(k−1)/255` = 0.392%/0.784%/1.569% | 只在"同记录图保证同 batch"时成立，TIP 是逐行 iid 采样 |

结论：**官方 DVM（`k=1`）上这个效应不存在；`k>1` 的数据集上，成对层面的污染是万分之一量级，anchor 层面才到千分之一量级。** 想让它成为可测的训练信号，要么用大 `k` 数据集，要么在采样器上保证同记录同 batch（这本身就是一种方法选择，需要写清楚）。

拿不到的数：DVM `Image_table` 每广告图像数的**分布**（figshare `api.figshare.com/v2/articles/19586296` → 403；本机 TLS `SEC_E_NO_CREDENTIALS`；web_fetch 不接 156MB CSV）、DVM 用户手册里 `Predicted_viewpoint` 的角度定义（web_fetch 拒 `application/pdf`）、UKBB 原始 z 层数分布（需授权数据）。复算脚本与理由见 [findings/images-per-record.md](findings/images-per-record.md)。

## 3. 三条文献线的对照

### 3.1 错误负样本与多正样本对比学习

完整条目见 [lit/a_false_negatives.md](lit/a_false_negatives.md)（12 篇，逐条用 arXiv API 核过标题/作者/编号）。要点：

- 多正样本目标本身成熟：SupCon 的 `L_out`（[arXiv:2004.11362](https://arxiv.org/abs/2004.11362)）给出"锚点 + 多正样本"的标准形式；MIL-NCE（[arXiv:1912.06430](https://arxiv.org/abs/1912.06430)）是**结构上最同型的一篇**——一段文本对多个视频片段，取 max over positives，把它对调成"一行表格 ↔ 多张视图图"几乎逐项对应，但领域是视频-文本。
- 假负样本的伤害有量化：FNC（[arXiv:2011.11765](https://arxiv.org/abs/2011.11765)）在 ImageNet 上 1% 标签微调 +5.8% top-1；IFND（[arXiv:2106.03719](https://arxiv.org/abs/2106.03719)）给出"语义概念越多、假负样本负面影响越大"的条件性结论——DVM-CAR 有 899 车型，属高风险情形。
- 两条替代路线：改分母（Debiased CL，[arXiv:2007.00224](https://arxiv.org/abs/2007.00224)）与补正样本（NNCLR，[arXiv:2104.14548](https://arxiv.org/abs/2104.14548)，ImageNet 线性评估 71.7→75.6）。
- 最接近的工程配方：MAFA（[arXiv:2312.06112](https://arxiv.org/abs/2312.06112)）把假负样本挖出来转正 + label smoothing，但它的分组来自文本相似度挖掘，没有表格模态；GloFND（[arXiv:2502.20612](https://arxiv.org/abs/2502.20612)）把检测扩到全数据集，正好对应"同组样本可能落在 batch 外"。
- 表格+图像一侧的天花板：M5Product（[arXiv:2109.04275](https://arxiv.org/abs/2109.04275)）证明"表格当模态做对比预训练"可行，但其对比目标是商品级一对一。

### 3.2 多实例 / 多视角 / 多切片医学图像与电子病历

完整条目见 [lit/b_multiview_medical.md](lit/b_multiview_medical.md)（12 条主条目 + 9 条补充，均经 arXiv API 核过元数据；ViTa、MaMA 读到全文）。这一侧正好把两条路线各走了一遍，是本项目最直接的对照系：

- **先聚合再一对一**（主流）：ViTa（MedIA 2025，[arXiv:2504.13037](https://arxiv.org/abs/2504.13037)）把一次检查的切片平均池化成一个图像表征，然后对表格/文本走行级 InfoNCE——**它用聚合消灭了假负样本，而不是把同检查的切片当正样本**。代价是池化丢掉了切片级证据。
- **多视角作多正样本**：MaMA（IPMI 2025，[arXiv:2409.18119](https://arxiv.org/abs/2409.18119)）在乳腺 X 线 + 自动生成的报告文本上，把同一 study 内的另一张视角图采样为正样本，对原图与采样图**同时**算对称图文 InfoNCE，并叠一个"同 study 图像–图像"对比项；EMBED 上 BI-RADS 线性探测 **bACC 39.75 / AUC 77.50 vs MM-MIL 35.11 / 76.12**。注意它只做到"每步多采一张视角图"（等价于把一行复制成两条 1:1 项相加），**不是**对整组图做 bag 级多正样本，也没有处理"同记录内的图仍互为负样本"的一般形式。
- 其余路线：多实例学习（MIL）把一袋切片聚合成一个 logits（MM-MIL 即 MaMA 的基线）；LLaVA-style 的"多图一起喂"（如 Med-MLLM 类工作）属于生成式路线，不在对比学习范畴。
- 结构性差别（对本项目最关键）：医学侧的"多图"是**不同切片/不同视角的图像**，组内图像内容不同，聚合或作正样本都带来新信息；而表格-图像场景里，同记录的多张图共享**完全相同的一行表格**，正样本之间只差在图像侧。这既是"最干净的多正样本"，也可能是"收益最小"的那种。

### 3.3 图像-表格多模态预训练（2023–2026）与 TIP 族工作

完整谱系见 [lit/c_image_tabular.md](lit/c_image_tabular.md)（TIP 的 53 条引用逐条归类 + 五组同期工作）。要点：

- **三代谱系，但没有一代碰样本粒度**：MMCL（CVPR 2023）确立"SimCLR + SCARF 式表格增广"的两模态对比；TIP（ECCV 2024）做成"先预训练再微调"的两阶段 + ITC/ITM/MTM 三任务；第三代分两股——STiL（CVPR 2025）往半监督走，ViTa（MedIA 2025）、TGV（WACV 2026）、Cross-Tabular Barriers（AAAI 2026）往"配对怎么造"走。**第三代承认了"同一记录有多张图"，但处理方式是聚合或换配对对象，不是改损失的正样本集。**
- **TIP 的 53 条引用里没有一条主题是"一表多图"或"多正样本"**：一半是缺失/不完整模态（DFPL、CMML、Resilient VT、MMAP、GAUGE、DIS2 等），其余是表格基础模型接入（TIME、MultiModalPFN）、基准（MulTaBench、VT-Bench）、跨队列迁移（Cross-Tabular Barriers）、医学与工业落地，再加 2 篇综述。
- **同用 DVM 的工作也还是一对一**：No Data? No Problem（[arXiv:2512.19602](https://arxiv.org/abs/2512.19602)）沿用 TIP 的 70,565 个配对研究表格缺失；Cross-Tabular Barriers（[arXiv:2512.14026](https://arxiv.org/abs/2512.14026)）的配对定义直接写 "positive pairs are formed by aligning image and tabular embeddings from the same sample"。
- **最该防守的一条：TGV（WACV 2026，[arXiv:2503.14998](https://arxiv.org/abs/2503.14998)）已经正面处理了这个设定下的假负样本**，但它的解法是"换配对对象"——原文：*"Instead of relying on different views of the same image for training, TGV defines pairs between different subjects in the batch based on their tabular similarity."* 也就是说：它承认"同一条记录的多个视图"这一结构，却选择用它**之外**的样本构造正对。本文若主张"把同记录多图当正样本"，就必须证明这条路在收益上不输于 TGV（跨记录相似配对），否则会被归入"另一种正则化"。
- **一个容易吃掉全部增益的混淆项**：Encoder Choice（[arXiv:2607.07756](https://arxiv.org/abs/2607.07756)）显示换表格编码器（尤其 TabPFN 类）能显著改变图-表预训练的结果。实验里表格/图像编码器必须固定，否则任何提升都可能是编码器带来的。
- **最接近的三条各只解决一半**：ViTa 用池化消灭多图（医学、有收益路线）；TGV 换配对对象；MaMA 把多视角作正样本但只做图-文、每步多采一张（3.2）。

### 3.4 数据集与评测证据

完整核对见 [findings/images-per-record.md](findings/images-per-record.md)。要点：

- **TIP 自己的两个数据集都是 `k=1`**：DVM 去重后 176,414 条一图一表；UKBB 每名受试者一个 `sa_es_ed_mm.npy`（210×210×3，3 通道 = 同一中间 z 层在 ED/中间相位/ES 三个时相），36,167 对 = 36,167 名受试者（由 72/18/10 划分与论文三个分割数精确吻合推出，属推断）。
- **天然多图对一表、且 `k` 已知的候选集**（数据集链接、已核数字与拿不到的数，见 [findings/images-per-record.md](findings/images-per-record.md)）：ABO（147,702 商品 / 398,212 目录图 = **2.70** 图/商品；>8,200 商品各有 **72** 张 360° 图）、DeepFashion（>800,000 图，50 类 1,000 属性）、MIMIC-CXR-JPG（**377,110** 张片 / **227,827** 次检查 ≈ 1.66）、CAMELYON17（200 患者、1,000 切片、**每患者固定 5 张**）、PASTIS（2,433 条时序，每条 **38–61** 帧，124,422 地块）。
- 结论：**"多图对一表"在数据上不稀缺，稀缺的是有人把它做成图像-表格对比预训练并报告收益。** TIP 选了 DVM/UKBB 这两个 `k=1` 的数据集，等于把这个问题绕过去了。

## 4. 这是不是空白：判定与边界

**判定：是方法空白，不是"没人想到"的空白；且原初的问题陈述必须改。**

| 判断 | 结论 | 依据 |
|---|---|---|
| 「一条表格记录 ↔ 它的多张图像」被写进图像-表格预训练的目标函数 | **没有**：三组检索（谱系、TIP 引用者、多正样本×表图）均未命中 | [lit/c_image_tabular.md](lit/c_image_tabular.md)、[lit/a_false_negatives.md](lit/a_false_negatives.md) |
| 官方 TIP 在 DVM 上把同记录多图当负样本 | **不成立**（`k=1`，占比 0%） | [findings/pairing-evidence.md](findings/pairing-evidence.md) 第 6 节 |
| 一表多图设定被任何已发表工作作为"设定"提出 | 没有；最接近的 MaMA 是图-文、ViTa/TGV 靠聚合绕开 | 3.2、3.3 |
| 空白值得填 | 取决于 `k` 与采样（第 2 节），且需与"先聚合再一对一"正面比较 | — |

边界（写作时必须写清，否则会被打回）：

1. **聚合路线已经是主流且有收益**（ViTa：切片平均池化 + 行级 InfoNCE）。本文若只做"多正样本"，必须证明它优于聚合，而不是优于一对一。审稿人第一个问题会是"为什么不直接把图取平均"。
2. **MaMA 已经证明"多视角作正样本"在图-文上有效**（EMBED bACC 39.75 vs 35.11）。本文的增量只能是：(a) 表格模态（不是模板化文本）、(b) bag 级全正样本（不是每步多采一张）、(c) 在多切片/多视角两张数据集上验证。
3. **表格行在组内完全冗余**：同记录的多张图共享同一行表格，这在医学侧不成立（不同切片对应的表格是同一行，但图像信息差异大）。冗余度高意味着"多正样本"提供的新信息少于医学侧，增益可能更小——这是本文最可能在实验上失手的地方。
4. **官方数据 `k=1`**：所有"修复 TIP"的叙事都不成立。动机必须写成"一对一目标迫使丢弃 88% 的图像"，即**设定扩展**，不是 bug 修复。

## 5. 最小可行实验设计

### 5.0 选哪个数据集造出 `k>1`

官方 DVM/UKBB 都是 `k=1`，要研究就必须自己造出多图记录。三条路，按可控性排序：

| 方案 | `k` | 优点 | 风险 |
|---|---|---|---|
| DVM 去掉 `drop_duplicates` | 均值 5.87，**分布未知** | 表格侧完全现成、与 TIP 论文可比 | 簇大小不可控；多视角可能高度重复；图像要重新解压/缩放（1.45M 张） |
| CAMELYON17 | **每患者固定 5 张** | `k` 已知且整齐，医学多实例文献可直接对照 | 表格模态弱（需自己造患者级表格特征），偏离 TIP 设定 |
| PASTIS | 每条 **38–61 帧** | `k` 大，时序帧天然同记录 | 表格侧同样要造；与"广告多视角"语义不同 |

推荐：**主实验用 DVM（可比性最好），把 CAMELYON17 作为 `k` 可精确控制的补充实验**。若 DVM 的簇大小分布能拿到（`Image_table` 全表），优先按分布分层采样而不是按均值。

### 5.1 前提

多视角数据在服务器：`configs/dvm.yaml:11-13` 的 `data.root: /backup01/caiwang/DVM/dvm_complete_v3`、`data.raw_root: /backup01/caiwang/DVM`、`data.image_root: /backup01/caiwang/DVM/resized_DVM`。实验必须在服务器上做，本地只能读代码。

### 5.2 数据侧改动（三处）

1. `prepare.py:105-106`：去掉 `images.drop_duplicates("Adv_ID")`，改为按 `Image_ID` 保留全部视角图；每行样本键从 `Adv_ID` 变为 `(Adv_ID, Image_name)`。
2. `prepare.py:114-115`：`validate="one_to_one"` 改为 `many_to_one`（一条广告的多张图 ↔ 一行表格特征）。
3. `data/dvm.py:99-102`：manifest 增加 `adv_id` 列，`__getitem__` 一并返回（作为 loss 的分组键）。manifest 目前由 `read_split` 提供 `sample_id` 与 `image_npy`，分组键需要新增而非复用 `sample_id`。

### 5.3 损失侧改动（两处，必须同时改）

1. `models/losses.py:7-13`：`labels = torch.arange(...)` 换成按 `adv_id` 构造的 0/1 正样本掩码，按 SupCon `L_out` 归一化；双向两项同步改。温度先固定 0.1，一次只改一个变量。
2. `models/tip.py:57-66` + `models/losses.py:43-52`：ITM 的负采样在 `fill_diagonal_(0)` 之外再屏蔽同组；正对定义从"第 i 行"改成"表 ↔ 该组任一视图"（bag 级）。**不改 ITM 会抵消 ITC 的改动**。

### 5.4 评测与对照

- 主评测直接复用现有两个参照：`evaluate.py --experiment mean` 与 `--experiment tip_direct`（`docs/EXPERIMENTS.md:24-35`），指标读 `categorical_macro_over_fields`、`numerical_macro_standardized`。
- 图像失效对照已有现成开关：`configs/dvm.yaml:77` 的 `evaluation.image: normal | zero | shuffle`（实现见 `data/dvm.py:134-137`）——`shuffle` 恰好给出"表格配到别的样本的图像"这一反事实，可用来验证模型是否真的在用同记录的视图信息。
- 表征层面加对齐-均匀性指标与检索 Recall@1/5，否则分类精度的小幅提升无法归因。
- 必须打败的基线（同数据、同编码器、同训练预算）：
  - (a) 行级 InfoNCE + **随机采一张图**（官方 TIP 的做法，等价于 1:1）；
  - (b) **mean / attention pooling + 1:1**（ViTa 路线，必须正面比较"先聚合再一对一"）；
  - (c) 多正样本 InfoNCE（真 `adv_id` 分组，本文方法）。
- 三个归因对照，用来分辨提升从哪来：
  - (d) **随机分组伪 `adv_id`**——若 (d)≈(c)，说明提升只来自"多正样本正则化/有效负样本数"，与"同记录"无关；
  - (e) **多图 + 跨记录相似正样本**（TGV 式配对）——若 (e)≈(c)，说明"用同记录的图"不比"用相似的别人"更重要；
  - (f) **Rand1LH**（每步从组内随机采一张正样本，KDD 2026 报告它是强基线）——若 (f)≈(c)，多正样本的收益来自"采到的那张恰好不同"而非"全组入账"。
- 编码器固定：表格与图像编码器、预训练预算、图像分辨率全部冻结（Encoder Choice 的教训），只改配对与损失。

### 5.5 预算与读数

训练上限 500 epoch、按 `val/mtr` 早停（`configs/dvm.yaml:59`、`docs/EXPERIMENTS.md:20`），每个对照都是同等预算。**batch size 必须匹配**：多正样本会等效削减有效负样本数，(b) 若不与 (a) 在同一有效负样本量下比较，"收益"可能只是"batch 变小"。

## 6. 风险与致命缺陷清单

0. **原命题已被证伪，叙事必须换**（已发生）。"TIP 把同记录多图当负样本"在官方 `k=1` 预处理下不成立。剩下的命题是"TIP 为了维持一对一目标而丢弃 88% 的图像，多图记录的对齐方式从未被研究"。后者更像"扩展设定 + 方法"，不像"修 bug"；写成前者会被审稿人一句 `drop_duplicates` 打回。**这是本项目最大的写作风险，不是实验风险。**
1. **效应量可能测不出**。`k=1` 时恒为 0；`k>1` 时成对层面是万分之一量级（第 2 节），anchor 层面千分之一。若不做大 `k` 或不做采样控制，精度差异会落在噪声内。缓解：选 `k` 已知且大的数据集（CAMELYON17 每人 5 张、PASTIS 38–61 帧）、增大 batch，或把"碰撞率"本身作为主结果报告。
2. **"容易的正样本"**。同广告的不同视角高度相似（同一辆车、相近背景），把它们当正样本可能只是让任务变简单，等效于缩小 batch。必须做 batch 匹配对照与 (c) 随机分组对照，否则无法排除。
3. **增量性**。改动集中在几行 loss，审稿人会问"为什么不是在 TIP 上加 SupCon 就完事"——尤其官方仓库里已经有 `kpositive_loss_clip.py`。需要机制分析（碰撞率统计、视角注意力权重、"用同组视图 vs 用别人的视图"的对照）撑起贡献，并把"先聚合再一对一"这一主流做法作为强基线。
4. **与同期工作的重叠**。ViTa（切片池化 + 行级 InfoNCE）、MaMA（多视角作多正样本）分别在医学侧把两条路线各走了一遍，TGV（WACV 2026）更进一步——它**正面处理了表-图的假负样本**，只是解法换成"跨受试者按表格相似度重配对"（3.3）。本文必须说清"用同记录的多图"比"用相似的别人"强在哪，否则会被归入"另一种正则化"。另外，表格行在组内**完全相同**（不像不同切片/不同视角的图），这既是"最干净的多正样本"，也是"信息量最低的多正样本"——增益很可能小于医学侧。
5. **数据与算力**。多视角重建 + 500 epoch 训练全部在服务器；本地无法先验证管线。建议先在 `front_view_only` 与 `all_views` 的小子集上跑通 3–5 epoch。

## 7. 尚未确定的事项

- **DVM 的簇大小分布**：只知道均值 5.87（唯一 `Adv_ID` 247,236 / 图 1,451,784），分布拿不到（第 2 节）；选 DVM 做实验时不能用"均值 5.87"当簇大小。
- **官方 `Predicted_viewpoint` 的角度定义**：手册 PDF 拿不到，因此"多视角"到底是几个标准角度、同广告的图是否可能几乎重复，未核。
- **batch 内同组碰撞率的实测值**：需在服务器上统计（`k>1` 时才有意义）。
- **`num_classes` 不一致**：官方 `configs/dataset/dvm_all_server.yaml:8` 写 286，论文写 283 类。不影响本问题，但引用数字时要说明用哪个。

