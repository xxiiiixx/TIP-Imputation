# 一表多图：代码与数据两侧的证据

核查对象：
- 官方仓库 `siyi-wind/TIP`，commit `87c19085843314262ccc077a86ebb3368d903727`（下称"官方"）。
- 本地仓库 `TIP-Imputation`，分支 `research/one-table-multi-image`，基于 `main@8cdad64`（下称"本地"）。

结论先说（**2026-10-22 更正**）：

- **损失侧**：官方与本地都是行级一对一（ITC 标签恒为 `arange`）。这一条经官方代码全文核实，成立。
- **数据侧**：官方 DVM/UKBB 的预处理**同样是一条记录只留一张图**（`k=1`）。我最初据 notebook 分支缩进读成"`_all_views` 分支不去重"，这是误读——`drop_duplicates` 在 cell 内是零缩进、无条件执行。因此"官方数据里同记录的图互为负样本"这条链**不成立**，更正记录见第 6 节，数据侧细节见 [images-per-record.md](images-per-record.md)。

所以准确的现状是：**TIP 的对比目标只能表达一对一，而它的预处理把多图记录压成了一图记录，两者互相"配套"；代价是官方 DVM 的 1,451,784 张图像里只用了 176,414 张。** 原假设"官方把多图当负样本"被推翻，"一表多图设定从未被测试"仍然成立。

## 1. 两侧对照

| 问题 | 官方 | 本地 |
|---|---|---|
| 一条表格记录配几张图 | **1 张**：`Image_table` 有 247,236 个唯一 `Adv_ID`，但 `drop_duplicates(subset=['Adv_ID'])` 无条件执行，最终 176,414 行、每行一张图 | 1 张：`prepare.py:106` 对 `Adv_ID` 去重；`prepare.py:114-115` 合并时断言 `validate="one_to_one"` |
| ITC 的正负样本怎么定 | 行级标签：第 i 行图像配第 i 行表格为正，其余全负（`labels = torch.arange(...)`，第三个入参 `indices` 从未使用） | 同左，`models/losses.py:10` `labels = torch.arange(len(image))` |
| ITM 的负样本怎么来 | 正对 B 个 + 困难负对 2B 个，按批内 ITC 相似度采样 | 同左，`models/tip.py:57-66`、`models/losses.py:43-52` |
| 同记录的其它图处在哪 | 已被丢弃，不进 batch（`k=1`） | 不存在（已被去重） |

## 2. 官方：`_all_views` 指"不限视角"，不是"一广告多行"

`configs/dataset/dvm_all_server.yaml`（官方）四组数据全部落在 `_all_views` 上：

```
labels_train: labels_model_all_train_all_views.pt
data_train_imaging: train_paths_all_views.pt
data_train_tabular: dvm_features_train_noOH_all_views_physical_jittered_50.csv
field_lengths_tabular: tabular_lengths_all_views_physical.pt
```

`data/create_dvm_dataset.ipynb`（本地副本 `.scratch/official_create_dvm.ipynb`，含作者执行输出）里，`addendum = '_all_views'` 在两个分支都被赋值，含义是**不限制 `Predicted_viewpoint==0`**，只是文件名后缀。真正决定样本粒度的是同一 cell 里的：

```python
if front_view_only:
  image_data = image_data[(image_data["Quality_check"]=="P")&(image_data["Predicted_viewpoint"]==0)]
image_data.drop_duplicates(subset=['Adv_ID'], inplace=True)   # 零缩进：两条分支都执行
```

后续 `merge` 之后 `assert data_df["Adv_ID"].is_unique` 通过，最终 `176,414` 行。数量链是：`Image_table` 1,451,784 张图 / 247,236 个唯一 `Adv_ID`（均值 5.87 图/广告，21,019 个广告完全无图）→ 按 `Adv_ID` 去重 → 与表格关联 → 176,414 条样本（70,565 / 17,642 / 88,207 = 40/10/50）。

> 我最初把 `if front_view_only:` 的缩进判断反了，据此写成"全视角分支不去重、一广告多行、assert 是遗留断言"。实际 `repr` 逐行核对：`drop_duplicates` 唯一出现一次且零缩进；`assert` 有执行记录（exec 无输出即通过）。**原始误读与更正理由保留在第 6 节**，不再据此推断官方数据形态。

## 3. 官方与本地：损失都是一对一

ITC（本地 `models/losses.py:7-13`，与官方 `utils/clip_loss.py` 计算一致）：

```python
def contrastive(image, table, temperature=0.1, alpha=0.5):
    logits = F.normalize(image, dim=1) @ F.normalize(table, dim=1).T / temperature
    labels = torch.arange(len(image), device=image.device)
    return alpha * F.cross_entropy(logits, labels) + (1 - alpha) * F.cross_entropy(
        logits.T, labels
    ), logits
```

`labels` 是 `arange`，即**假设第 i 行图像只与第 i 行表格匹配**。batch 内任意两行若来自同一 `Adv_ID`，它们的图像-表格对在损失里是负样本——这就是 false negative。官方 k=1 的数据里没有这种行（第 2 节），所以该机制在官方训练中不触发；它只在数据是 k>1 时才出现。

ITM（本地 `models/tip.py:57-66`）：

```python
nt, ni = negative_indices(logits) if negatives is None else negatives
pos = self.encoder_multimodal(t, f)[:, 0]
neg = self.encoder_multimodal(torch.cat([t, t[nt]]), torch.cat([f[ni], f]))[:, 0]
z = self.itm_head(torch.cat([pos, neg]))
labels = torch.cat([torch.ones(len(f)), torch.zeros(2 * len(f))]).long()
```

负样本按批内相似度采样（本地 `models/losses.py:43-52`）：

```python
wt = (logits.softmax(1) + 1e-4).fill_diagonal_(0)
wi = (logits.T.softmax(1) + 1e-4).fill_diagonal_(0)
return torch.multinomial(wt, 1).squeeze(1), torch.multinomial(wi, 1).squeeze(1)
```

**这一步在官方数据上挑不到同记录图，只有在 k>1 时才会放大问题**：采样权重 ∝ softmax(ITC 相似度)，而同记录的图与本行表格的相似度天然偏高，若它们同时在 batch 里就更容易被抽中当"困难负样本"，模型被要求把"本来就该靠近"的样本对推远——这正是文献里的 hard-negative 陷阱（FNC `2011.11765`、IFND `2106.03719`）。但在官方 k=1 的数据里，batch 内不存在同一 `Adv_ID` 的第二行（第 2、4 节的结论），所以这一步现在只会挑到别的记录。
>
> 2026-10-22 之前本节写的是"同一广告的不同视角图…更可能被抽中"，那是在"一广告多行"的误读下写的，与第 2 节的更正冲突，现按 k=1 改写。

## 4. 本地与官方都把多图压成了一图

`prepare.py:105-106`：

```python
images["Adv_ID"] = images["Image_ID"].str.split("$$", regex=False).str[:2].str.join("$$")
images = images.drop_duplicates("Adv_ID")
```

`prepare.py:114-115`：

```python
df = df.merge(images[["Adv_ID", "Image_name", "Predicted_viewpoint"]],
              on="Adv_ID", validate="one_to_one")
```

一行一条广告，`validate="one_to_one"` 直接禁止一对多。本地 `docs/TIP_differences.md` 也把"完整样本 = 关联四尺寸后删除任一输入缺失的广告"写成协议的一部分——协议本身建立在"一条记录一条样本"之上。

**因此**：官方数据里没有这个问题；想研究"一表多图"，必须自己造出 `k>1` 的样本（去掉 `drop_duplicates`、把 `validate` 放宽、样本键从 `Adv_ID` 改成 `(Adv_ID, Image_name)`），再改损失侧。这是个跨数据与损失两侧的改动，不是"换个 loss 函数"就完事——见 [research-report.md](../research-report.md) 第 5 节的设计与成本评估。

## 5. 对本目标的判定（更正后）

| 判断 | 证据 | 结论 |
|---|---|---|
| 官方 DVM 主配置是多图对一表 | 原依据（`_all_views` 分支不去重）经 repr 逐行复核**不成立**：`drop_duplicates(subset=['Adv_ID'])` 零缩进、无条件执行；`assert data_df["Adv_ID"].is_unique` 通过；最终 176,414 行 | **推翻**：官方是 `k=1` |
| ITC/ITM 把同记录的图当负样本 | `models/losses.py:10` 行级 `arange` 标签；官方 `utils/clip_loss.py` 同样 `labels = torch.arange(...)` 且第三入参未使用；困难负采样按相似度加权 | **代码层面成立，但官方数据里没有同记录图可判负**（`k=1`）→ 该现象需要 `k>1` 的数据才出现 |
| 本地实现退化为一对一 | `prepare.py:105-106`、`prepare.py:114-115` | 成立；且**与官方预处理一致**，不是本地特有的偏差 |
| 官方丢弃了大量可用图像 | `Image_table` 1,451,784 张 / 247,236 个唯一 `Adv_ID`（5.87 图/广告）→ 去重后 176,414 行 | 成立：约 1.27M 张图未被使用 |

## 6. 更正记录：我最初对 notebook 缩进的误读

2026-10-22 之前，本文档写过"官方 `_all_views` 分支不去重、一广告多行、`assert` 是遗留断言"。这是**错的**，误读来源与更正值：

| 项 | 原说法 | 复核后 |
|---|---|---|
| `drop_duplicates` 的作用范围 | 只在 `if front_view_only:` 分支内 | cell 内零缩进，两条分支都执行 |
| `assert data_df["Adv_ID"].is_unique` | "若跑全视角分支会失败，属遗留断言" | 该 cell 有执行、无报错 → 断言通过，因为数据确实唯一 |
| `_all_views` 的含义 | 一广告多行样本 | "不限制 `Predicted_viewpoint==0`"，仅文件名后缀 |
| 官方样本粒度 | 多图对一表 | 一图一表（`k=1`），与本地 `prepare.py` 相同 |

教训：notebook 的分支语义必须用 `repr` 逐行看缩进或用作者执行输出验证，不能凭"分支名/文件名后缀"推断样本粒度。全文数据链与证据见 [images-per-record.md](images-per-record.md)。

## 7. 补充复核：官方 ITC 的第三个参数实际未被使用，且仓库里已有可替代的损失实现

从官方仓库（`siyi-wind/TIP` @ `87b39b4d`）取全文核实了两点，都会影响"怎么改"的判断：

1. **ITC 拿到 `y`，但没用。** 调用处 `models/Tips/TipModel3Loss.py` 传了三个参数：

   ```python
   loss_itc, logits, labels = self.criterion_train_itc(z0, z1, y)
   ```

   而 `utils/clip_loss.py` 的签名是 `forward(self, out0, out1, indices=None)`——第三个参数叫 `indices`，函数体里从未引用，标签一律是：

   ```python
   labels = torch.arange(len(out0), device=out0.device)
   ```

   所以正文里"行级 `arange` 标签"的结论**由官方代码本身确认**，不是本地实现的偏差；返回的 `labels` 也是这个 `arange`，与传入的行标签无关。这意味着：把"同记录的其他视角"变成正样本，必须改 `CLIPLoss` 的标签构造，光在 `training_step` 里传更多信息没用。

2. **官方仓库里已有 SupCon / k-positive / remove-false-negative 的实现，但 TIP 的对比路径没用它们。** 文件与引用位置（`gh api search/code` 核实）：

   | 实现 | 位置 | 被谁用 |
   |---|---|---|
   | `CLIPLoss`（1:1，本目标讨论的对象） | `utils/clip_loss.py` | `models/Tips/TipModel3Loss.py`（唯一引用 `criterion_train_itc` 的文件） |
   | `KPositiveLossCLIP`（k 正样本，需预计算相似度矩阵，`threshold=0.9`、`k=6`） | `utils/kpositive_loss_clip.py` | `models/MultimodalSimCLR.py` |
   | `SupConLossCLIP` | `utils/supcon_loss_clip.py` | `models/MultimodalSimCLR.py` |
   | remove-false-negative 损失 | `utils/remove_fn_loss.py` | `models/SimCLR.py`、`models/MultimodalSimCLR.py`、`models/ImagingModel.py`、`models/Tip_utils/Tip_downstream*.py` |

   即：这些替代损失属于同一代码库里的 SimCLR 对比训练路径（配置里的 `train_similarity_matrix`、`threshold: 0.9`、`k` 等键正是为它准备的），TIP 的表格-图像 ITC 仍然是 `CLIPLoss`。**因此"空白"不是"没人写过代码"，而是"没人在表格-图像且一条记录多张图的设定下，把多正样本 ITC 用起来并报告收益"**——落地时可以直接复用 `kpositive_loss_clip.py` 的写法（把相似度矩阵换成"同记录"指示矩阵），不必从零写损失。
