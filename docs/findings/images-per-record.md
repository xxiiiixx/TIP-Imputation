# 每表格记录对应图像数：证据与量级

核查对象：DVM-CAR（论文 arXiv:2109.00881，站点 deepvisualmarketing.github.io）、TIP（arXiv:2407.07582）官方仓库 `siyi-wind/TIP` 的 DVM 与 UK Biobank 两条预处理链、以及本地 `.scratch/official_create_dvm.ipynb`（官方 notebook 的本地副本，含作者执行输出）。

## 结论

1. **DVM-CAR 原始数据确实是一表多图，均值 5.87 张/广告**：全库 1,451,784 张图像，Image_table 里出现的不同 `Adv_ID` 有 **247,236** 个 ⇒ 1,451,781 / 247,236 = **5.87（±0.01）**。这是均值，**不是**每广告 k 的分布；分布、分位数、"多图广告占比"本次**无法取得**（见末节）。若把所有广告（含无图的 268,255 个）当分母则是 **5.41**。
2. **但 TIP 官方的 DVM 样本层面 k = 1，多图被无条件去掉了**。官方 `data/create_dvm_dataset.ipynb` 在读完 Image_table 后立刻执行 `image_data.drop_duplicates(subset=['Adv_ID'], inplace=True)`（本地副本 `official_create_dvm.ipynb:355`，缩进与 `if front_view_only:` 同级 ⇒ **两条分支都去重**），随后 `assert data_df["Adv_ID"].is_unique`（`:712`），最终 176,414 行（`:1517`）、每行一个 `Image_name`。`_all_views` 只是硬编码的文件名后缀（`:1556`、`:1575`），含义是"不限制 `Predicted_viewpoint==0`"，**不是**"一广告多行"。
3. **因此，官方 TIP 的 DVM 数据里"同一记录的两张图互为负样本"这一机制精确等于 0**：不存在同一 `Adv_ID` 的两行。论文里的 176,414 / 70,565 / 17,642 / 88,207 是同一批广告按 40/10/50 切三份（176,414×0.4 = 70,565.6，×0.1 = 17,641.4，×0.5 = 88,207），不是"广告数×图数"。
4. **UK Biobank 侧同样是 1 张图/受试者**：官方 `preprocess_cardiac_image.py` 每名受试者只产出一个 `sa_es_ed_mm.npy`，形状 210×210×**3 通道 = 三个心动时相**（ES / 中间相位 / ED）的**同一张中间层切片**，不是 3 张切片，也不是多切片袋。**36,167 = 36,167 名受试者**（推断，见 UK Biobank 节的比例核对）。
5. **量级**（题设条件式 `(k−1)/255`，batch=256）：k=2 → **0.39%**；k=3 → **0.78%**；k=5 → **1.57%**。该公式**只在"同一记录的 k 张图保证落在同一 batch 内"时成立**；若按逐行 iid 采样（TIP 的实际做法），成对层面降到 `(k−1)/(N−1)` 量级，k=2/3/5 分别是 **0.0014% / 0.0028% / 0.0057%**（N=70,565）。两套假设差约 280 倍，用哪一个必须写明（见"错误负样本占比估算"）。
6. 对本地复现的直接含义：**在官方预处理下，"一表多图 ⇒ 错误负样本"这条因果链在数据侧是断的（k=1）**。如果本实验要用它，必须自己改回多图（去掉 `drop_duplicates`、样本键换成 `(Adv_ID, Image_name)`），且预期效应量应按第 5 点的第二套数字设计，按 batch 内直接碰撞去测大概率测不出来。

## DVM-CAR

### 官方公开的数字（有出处）

| 项目 | 数字 | 出处 |
|---|---|---|
| 图像总数 | **1,451,784** 张（JPEG，300×300，13.6 GB zip，已去背景） | 论文 arXiv:2109.00881v3，<https://arxiv.org/html/2109.00881v3>（数据集节） |
| 视角 | "selected from eight observation viewpoints"；视角由 ImageNet 预训练 CNN 分类器预测 | 同上（数据集节、Fig.1(a)） |
| 广告数 | "more than 0.27 million used car advertisements" | 同上（表格数据节，Ad table） |
| 表格 CSV | 六个：Basic / Sales / Price / Trim / Ad / Image，共 156 MB | 同上（表格数据节） |
| Image table 字段 | Genmodel ID、Image ID、Image name、**Predicted viewpoint**、**Quality check** | 同上（表格数据节） |
| 车型示例 | "138 car models sold in 2000, each with an average of 28 images"（**车型级**，不是广告级） | 同上 |
| 站点/许可 | <https://deepvisualmarketing.github.io/>，CC BY-NC | 站点 |

### 从官方 notebook 的执行输出读出的计数（本次最硬的一手数字）

本地副本 `.scratch/official_create_dvm.ipynb` 保留作者执行输出，行号即该文件行号：

| 量 | 值 | 位置与说明 |
|---|---|---|
| Image_table 原始行数 | ≈ **1,451,781**（最大索引 1451780） | `official_create_dvm.ipynb:250-296,339`；与论文 1,451,784 差 3 行 |
| 去重后（唯一 `Adv_ID`） | **247,236** 行 × 6 列 | `:296`、`:339`（输出 `<p>247236 rows × 6 columns</p>`，索引非连续 0,1,8,14,18 …, 1451780 ⇒ 是 `drop_duplicates` 之后的显示） |
| Ad_table 行数 | **268,255** | `:368`（`print(len(ad_data))`） |
| 关联 Price_table 后 | **224,724** | `:369`（`print(len(feature_df))`） |
| 类过滤（`minimum_population = 100`）后 | **176,414** 行 × 17 列 | `:1517`、`:1526` |
| 类别数 | notebook 用 `nclasses = 286` 计算低数据划分 | `:1683`（论文写 283 类，见末节） |

### 派生量（本次自己算，公式写明）

- 均值图像数/有图广告 = 1,451,781 / 247,236 = **5.872**（用论文的 1,451,784 得 5.8721）。
- 均值图像数/全部广告 = 1,451,781 / 268,255 = **5.412**。
- **无图广告** = 268,255 − 247,236 = **21,019** 个（占 Ad_table 的 7.8%），即在 Image_table 里一次都没出现过。
- 有图但在 Price_table 关联中丢失 = 247,236 − 224,724 = **22,512** 个。
- 最终进入训练的 = 176,414 个广告（= 176,414 行 = 176,414 张图）。

### 视角（viewpoint）字段含义

- `Predicted_viewpoint` 是**方位角度数**，取值 {0, 45, 90, 135, 180, 225, 270, 315}（notebook 输出里实际出现 0 / 45 / 90 / 135 / 180 / 225 / 315，见 `official_create_dvm.ipynb:200,218,254,290,784,853,876,1508,1514,1515`），对应论文说的 8 个观察视角。
- `0` 在官方代码里等同于"正面视图"：`if front_view_only: image_data = image_data[(image_data["Quality_check"]=="P")&(image_data["Predicted_viewpoint"]==0)]`（`:353-354`）。
- `Quality_check` 取值 `'P'`（通过）或 `NaN`（未通过/缺失）（同上输出列）。
- 各角度对应的具体车头朝向（哪个角是正前、哪个是正后）在 **DVM 用户手册 PDF** 里才有定义，本次**无法取得**（见末节）。

### 与仓库内 `docs/findings/pairing-evidence.md` 的读法分歧（重要）

`pairing-evidence.md:31-36` 读成"`_all_views` 分支不去重、一广告多行"，并解释 `assert is_unique` 是遗留断言。本次逐行核对原始 notebook 后认为**这个读法不成立**，三条证据：

1. `drop_duplicates` 在 `:355`，**缩进与 `if front_view_only:`（`:353`）同级**，不在 if 体内 ⇒ 无条件执行；`:354` 才是 if 体（两格缩进）。所以"去重"发生在两条分支**共同的上游**。
2. 去重之后的 `:711` merge 与 `:712` `assert data_df["Adv_ID"].is_unique` 在**同一单元内连续执行、且该单元有执行结果**（execution_count 6，输出为空表示断言通过，随后 exec 7 显示 `data_df` 的 `Adv_ID` 均为不同广告：`10_1$$1`、`10_1$$13`、`10_1$$16`…，`:765-878`）。
3. `:1555` `_ids = list(data_df['Adv_ID'])` 里的 `data_df` 就是那个 176,414 行、`Adv_ID` 唯一的帧；`:1583-1585` `train_df = data_df.set_index('Adv_ID').loc[train_ids]` 在唯一索引上 `.loc` 返回的行数 = id 数，不会展开。`:1629-1636` 保存 `train_paths{addendum}.pt` 只是"把路径列表另存以省内存"，行数与 `train_df` 相同。
4. `addendum = '_all_views'` 在 `:1556` 与 `:1575` **两条分支都赋值**，与 `drop_duplicates` 情况相同 ⇒ 文件名后缀不能作为"多图"的证据。

结论：**`_all_views` = "该次运行不筛选正面视图"，不是"一广告多行"。** 该配置下被保留下来的那张图是 Image_table 里该 `Adv_ID` 的**第一行**，可能是任意视角、且可能 `Quality_check` 为 `NaN`（例：`:327` 显示 `2_1$$1` 保留的是 viewpoint=45、Quality_check=NaN 的一张）。

## UK Biobank

### 每受试者几张 2D 切片：1 张（3 通道 = 3 个心动时相）

官方 `data/preprocess_ukbb/preprocess_cardiac_image.py`（<https://raw.githubusercontent.com/siyi-wind/TIP/main/data/preprocess_ukbb/preprocess_cardiac_image.py>），文件头注释原文：`Create cardiac image (3,210,210) from sa_ED, sa, sa_ES, and save as npy`。采样规则逐条：

- 对每个 `eid` 依次读 `sa_ES.nii.gz`、`sa.nii.gz`（一个完整心动周期）、`sa_ED.nii.gz`（`for cycle_position in ['sa_ES.nii.gz', 'sa.nii.gz', 'sa_ED.nii.gz']`）。
- **只取中间那一层 z**：`mid_heart_slice = im[:,:,im.shape[2]//2]`（ES 与 ED 都是）。
- 全周期序列上，取中间层，在前 **50 帧**里找与 ES 层体素重合最多的一帧：`im_slice = im[:,:,im.shape[2]//2,i]`，`overlap_es = (es_slice==im_slice).sum()`，最佳帧 `best_i_es`；再把该帧位置折半作为"中间相位"：`mid_beat_i = best_i_es//2`。
- 三层 stack 成 (3,210,210) → pad 成方形 → pad 到 210×210 → 按通道归一化 → 存 `<eid>/sa_es_ed_mm.npy`，落地形状 (210,210,3)。

所以：**每受试者 1 个 npy、1 张 2D 切片、3 个通道**。通道是 ED / 中间相位 / ES 三个**时相**，不是三个切片位置。这与"MRI 一个受试者有很多 z 层切片"的直觉不同——TIP 把层数压掉了。

配套证据：`create_image_tabular_split.ipynb`（<https://raw.githubusercontent.com/siyi-wind/TIP/main/data/preprocess_ukbb/create_image_tabular_split.ipynb>）里一个 eid 只配一条路径：`split_image_paths = [all_image_paths[k] for k in ids]`，`all_image_paths` 来自 `preprocessed_cardiac_npy_path.pt`（`eid -> npy path` 的 dict，见 `preprocess_cardiac_image.py` 末尾 `torch.save(all_npy_path, ...)`）。

### TIP 如何"抽切片"、36,167 对应多少受试者

- **不抽切片，只抽中间层**：如上，`im.shape[2]//2` 是唯一的位置选择；没有"每受试者取 n 层"的逻辑，也没有切片级 bag。
- 划分：`train_test_split(_ids, test_size=0.1, random_state=2022)` 再 `train_test_split(train_set_ids, test_size=0.2)` ⇒ **72 / 18 / 10**（`create_image_tabular_split.ipynb`）。注意该 notebook **整本已清空输出**（所有 `execution_count` 为 null），作者没留下行数。
- 论文（arXiv:2407.07582 §4）原文："The dataset contains **36,167 image-tabular pairs**, split into training (**26,040**), validation (**6,510**), and test (**3,617**) sets."
- 比例核对：36,167 × 0.72 = 26,040.24 → 26,040 ✓；× 0.18 = 6,510.06 → 6,510 ✓；× 0.10 = 3,616.7 → 3,617 ✓。**三个数恰好是 72/18/10 三份**，且划分对象是受试者 id 列表、每人一个 npy ⇒ **36,167 对 = 36,167 名受试者，每人 1 张图**（性质：由论文数字 + 代码划分比例推出的结论，论文本身没写受试者数；见末节口径说明）。
- 表格特征：TIP 用 **75 个疾病相关表格特征**（论文 §4），上游 `filter_cardiac_tabular_feature.py` 按 **158 个** cardiac field ID 从 UKBB `phenotype.csv` 过滤列（本次读到的是列过滤逻辑，未取得行数）。
- 上游来源：TIP 说 "Similar to [29]"，[29] = MMCL（arXiv:2303.14080，Hager/Menten/Rueckert，CVPR 2023），其摘要为 "using cardiac MR images and 120 clinical features from **40,000 UK Biobank subjects**" ⇒ TIP 的 36,167 人是 MMCL 队列（4 万人）经"有图 + 有标签 + 无 problem"过滤后的子集。
- UKBB 原始层数：中间层选择说明原始 SA cine 的 z 层数 **≥3 且随受试者变化**，但**具体层数分布本次无法取得**（需 UKBB 授权数据，仓库里只有 `/vol/biodata/data/biobank/18545/data` 这样的路径）。

## 其他天然多图对一表的数据集

| 数据集 | 一"表记录" | 多张图 | 已核数字 | 链接 |
|---|---|---|---|---|
| **Amazon Berkeley Objects (ABO)** | 一个商品 listing（metadata：品牌/型号/颜色/尺寸/材质/图案/风格…） | 商品目录图；部分商品另有 360° 环拍 | 147,702 个商品、**398,212** 张目录图（均值 2.70 张/商品）；>8,200 个商品各有 **72** 张 360° 图（共 586,584 张） | <https://amazon-berkeley-objects.s3.amazonaws.com/index.html> |
| **DeepFashion（In-shop Clothes Retrieval）** | 一个商品 id（店铺商品，带类别/属性标注） | 同一商品的多个模特姿态/角度照片 | 全库 >**800,000** 张图，**50** 类、**1,000** 属性，>300,000 跨姿态/跨域图对 | <https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html> |
| **MIMIC-CXR-JPG v2.0.0** | 一名患者/一次检查（报告 + 14 个 NLP 标签） | 同一检查的多张胸片（正位/侧位等） | **377,110** 张 X 光 / **227,827** 次检查 | <https://arxiv.org/abs/1901.07042> |
| **CAMELYON17（病理全切片）** | 一名患者（pN 分期标签） | 每名患者 5 张淋巴结全切片 | 200 名患者、**1,000** 张切片、**每患者 5 张** | <https://camelyon17.grand-challenge.org/Data/> |
| **PASTIS（卫星多时相）** | 一个地块（作物类别/实例 id） | 一串 Sentinel-2 时序影像 | 2,433 条时序，**每条 38–61 次观测**，覆盖 124,422 个地块 | <https://github.com/VSainteuf/pastis-benchmark> |

共同点：这些数据的"一表多图"都是**记录天然聚合多个观测**（多视角、多姿态、多次检查、多切片、多时相）。若直接按"一行一图、行号对齐"喂对比学习，同记录的行两两互为负样本；这些数据集正是检验该问题的合适场所（CAMELYON17 每患者固定 5 张、PASTIS 每条 38–61 帧，k 已知且大，效应最容易被放大）。

## 错误负样本占比估算

### 假设（务必随数字一起引用）

- batch 大小 **B = 256**，一条图行的负样本池 = batch 内其余 **255** 行。
- **每条记录 k 张图**，k 在记录间可能不同，这里只讨论"该记录的 k 张图 **全部在同一个 batch 内**"的条件式（即"按记录成组装 batch / 每记录占满 k 个槽位"的设计）。
- 负样本判定为"错误"仅因**同一表格记录**：不看别的重复来源（同车型同年同色的近似表格行、表格缺失导致的重复等）。
- 该记录内部的 k 张图，两两视为应靠近（正关系）。于是对每张图，池中 255 个负样本里有 **k−1** 个是"同记录"。

条件式：

```
错误负样本占比（成对层面） = (k − 1) / 255
```

### 题设三种情形

| k（图/记录） | 公式 | 占比 | batch 内错误负样本对数（B=256，每行 255 个负样本 → 共 256×255 = 65,280 对） |
|---|---|---|---|
| 2 | 1/255 | **0.392%** | ≈ 256 |
| 3 | 2/255 | **0.784%** | ≈ 512 |
| 5 | 4/255 | **1.569%** | ≈ 1,024 |
| 5.87（DVM 实测均值，视为 6） | 5/255 | **1.961%** | ≈ 1,280 |

### 换成 TIP 的实际采样方式（逐行 iid）

TIP 的 DVM 是 `DataLoader(shuffle=True)` 逐行采样，**不保证同记录的多行落在同一 batch**。设库内行数 N，则：某图行的 255 个负样本中，期望同记录数 ≈ (k−1)·(B−1)/(N−1)；**成对层面**占比 ≈ (k−1)/(N−1)；**anchor 层面**（至少有一个同记录负样本的图行比例）≈ (k−1)(B−1)/(N−1)。取 N = 70,565（TIP DVM 训练集）：

| k | 题设条件式 (k−1)/255 | 成对层面 (k−1)/(N−1) | anchor 层面 (k−1)·255/(N−1) |
|---|---|---|---|
| 2 | 0.392% | 0.00142% | 0.361% |
| 3 | 0.784% | 0.00283% | 0.723% |
| 5 | 1.569% | 0.00567% | 1.445% |
| 6 | 1.961% | 0.00709% | 1.807% |

两点必须说清：

1. **两套假设的成对层面差约 276 倍**（0.392% vs 0.00142%）。题设的 `(k−1)/255` 隐含"同记录必同 batch"，iid 采样下同记录碰撞本身就很稀有。
2. 巧合：N = 70,565 时 255/(N−1) ≈ 1/255，所以**anchor 层面**两套算法几乎重合（k=2 时 0.361% vs 0.392%）。看数字时要先问"这是成对层面还是 anchor 层面"，否则会把 276 倍的差异当成噪声。

### 与 TIP 实际的接口

- 官方 TIP 的 DVM 与 UKBB **都是 k = 1**（前述去重 + 每受试者一张 3 通道图）⇒ 上述占比**精确为 0**，这个机制在官方数据上不存在。
- 要度量它，必须先把数据侧改成多图（去 `drop_duplicates`、样本键 `(Adv_ID, Image_name)`、放宽 `validate="one_to_one"`）。改完之后 DVM 的 k 可用一个已知量：**5.87（均值）**，但分布未知，不能直接说"每条记录 5.87 张"来算簇效应。
- 另一条被 ITM 放大的路径：困难负样本按 `logits.softmax(1)` 采样，同记录的图与同一表格相似度最高，被抽中的概率远高于 1/255。上面的百分比是**均匀负采样**下的比例，**不是**困难负采样下的比例；后者只能实测，本次未测。

## 无法取得的数字

| 拿不到的东西 | 尝试过什么 | 为什么拿不到 |
|---|---|---|
| DVM-CAR **每 `Adv_ID` 图像数的分布/分位数/多图广告占比**（要 `Image_table.csv` 做 `groupby('Adv_ID').size()`） | ① 官方站点与论文只给总量；② figshare 取 DVM-CAR 表格文件：`https://api.figshare.com/v2/articles/19586296` → **HTTP 403 Forbidden**；③ 本机 `curl` 直连 → `curl: (35) schannel: AcquireCredentialsHandle failed: SEC_E_NO_CREDENTIALS`；`Invoke-WebRequest` → `The SSL connection could not be established`；④ `web_fetch` 只返回可解码文本，156 MB CSV 不可行 | 网络出口不通 + figshare 拒绝；表本体从未落到本地。**只能给均值 5.87 与"有图广告 247,236"两个点，不能给分布** |
| **DVM 用户手册 PDF 里 `Predicted viewpoint` 的角度定义**（哪个角是正前/正后） | `web_fetch` `https://deepvisualmarketing.github.io/site-assets/DVM_user_manual.pdf` → 内容类型 `application/pdf` 被拒（unsupported content type）；本机 TLS 不通无法下载后本地解析 | 同上网络限制。现只能用论文的"8 个视角" + notebook 输出里的角度值 {0,45,90,135,180,225,270,315} + 官方代码把 0 当正面视图 |
| **UKBB 每受试者原始 SA cine 的 z 层数分布 / 每受试者切片总数** | 读 `preprocess_cardiac_image.py`：只有 `im.shape[2]//2` 一处层选择，无统计输出；`create_image_tabular_split.ipynb` 整本输出被清空 | 需 UKBB 授权数据（仓库里只出现申请号 18545 的服务器路径 `/vol/biodata/data/biobank/18545/data`），本机无数据 |
| **36,167 的"受试者数"官方口径** | 论文全文 grep `subject / short-axis / cardiac / end-diast`：无受试者数；notebook 输出已清空 | 论文只说 "36,167 image-tabular pairs"。本报告的"= 36,167 名受试者"是由 **72/18/10 划分比例与三个分割数精确吻合** + **每 eid 一个 npy** 推出来的，属**推断**，不是原文数字 |
| **TIP 论文 283 类 vs notebook `nclasses = 286` 的差异解释** | 对照论文 §4（283 classes / 176,414 pairs）与 `official_create_dvm.ipynb:1683`（`nclasses = 286`） | 两者口径不同（283 可能是过滤后实际参与评估的类数），代码与论文都没写清，本次无法判定 |
| **另一类重复来源：不同 `Adv_ID` 但表格字段几乎相同**（同车型+同年+同色+近似里程）造成的错误负样本比例 | 需要 `Ad_table.csv` + `Price_table.csv` 做行间距离统计；与上面的网络限制相同 | 无数据。**这类重复与"一表多图"无关，但也让"一表一图 ⇒ 无错误负样本"这个推论变弱**，本次无法量化 |
