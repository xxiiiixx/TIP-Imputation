# P1：多图数据管线（可开关，不动官方默认行为）

P0 统计确认"一条记录还剩多张图"之后，P1 做的事只有一件：**让同一记录的多张图能进同一个 batch**，为后续多正样本损失（P2）准备数据。损失函数本身没有改，默认配置仍是官方一对一。

## 1. 改动清单

| 文件 | 改动 | 默认行为是否受影响 |
| --- | --- | --- |
| `prepare.py` | `merge_tables(..., multi_image=False, k_max=None, seed=2022)`：多图模式不再 `drop_duplicates("Adv_ID")`，改由 `sample_images_per_record` 抽图——**先保留首图**（正是 `drop_duplicates` 会保留的那张），再从其余图随机补 `k_max-1` 张（只从 `Predicted_viewpoint` 非空的图里补，避免抽到随后会被 `dropna` 删掉的行）；合并校验从 `one_to_one` 放宽到 `one_to_many`（左表一条记录、右表多张图）；车型筛选改按**记录数**计（与官方口径一致）；`sample_id` 改为 `Adv_ID$$Image_name`；`split_frames` 按记录分层，保证同记录不跨 split；`save_prepared` 增加 adv_id 跨 split 泄漏断言 | 否（`multi_image: false` 走原路径） |
| `data/dvm.py` | `DVMDataset.adv_ids`（manifest 无 adv_id 时回落 `sample_id`）；`__getitem__` 多返回 `"adv_id"`；`DVMDataModule.setup` 增 train/val 记录不交叠断言；新增 `GroupBatchSampler`：贪心把同组行打包进同一 batch，组间每轮重打乱 | 否（`group_sampler: false` 走原 shuffle） |
| `train.py` | 新增 `SamplerEpoch` 回调，每轮调用 `batch_sampler.set_epoch()` | 否（采样器没有 `set_epoch` 时跳过） |
| `configs/dvm_multi.yaml` | 新配置：`prepare.multi_image: true`、`prepare.k_max: 4`、`data.group_sampler: true`、数据与输出目录指向 `dvm_multi_v1` / `tip_multi_v1` | 新增文件，不覆盖 `dvm.yaml` |
| `tools/check_multi_prepared.py` | 数据集自检：每记录图像数、跨 split 记录泄漏、图像文件存在性、组批内同组正样本对数 | 新增只读工具 |
| `data/dvm_bag.py` | `DVMBagDataset`：一条记录一个样本，返回 `[n,3,H,W]` 图像 + `[17]` 表格；`collate_bags` 把变长 bag 补齐成 `[B,n,…]` + `bag_mask [B,n]`；`DVMBagDataModule` 按记录数分批，不需要组批采样器 | 否（`data.kind: bag` 才启用） |
| `models/tip_bag.py` | `TIPBag(TIP)`：图像按 mask 平均池化成 bag 表示；ITC 分 bag 级主项 + 图像级多正样本辅助项；ITM/MTR 复用 | 否（`model.kind: bag` 才启用） |
| `models/losses.py` | 新增 `multi_positive(image, table, labels, …)`：表格侧对同记录的多张图取正样本平均（SupCon 写法） | 否（原有 `contrastive` 未改） |
| `configs/dvm_bag.yaml` | bag 样本配置：`data.kind: bag`、`batch_size: 64`（按记录数）、`model.kind: bag`、`loss.image_aux_weight: 0.5` | 新增文件 |
| `tools/check_bag_batch.py` | 一个真实 batch 走完三项损失与反传，校验池化一致性、owner 对齐、梯度存在 | 新增只读工具 |

## 2. 在服务器上怎么跑

```bash
cd /path/to/TIP-Imputation && git fetch origin && git checkout research/one-table-multi-image && git pull

# ① 先跑 P0.1 统计，确认值不值得继续（go/no-go：筛选后均值 ≥2 且 ≥2 张占比 ≥20%）
python tools/count_images_per_record.py --raw-root /backup01/caiwang/DVM --json /backup01/caiwang/DVM/p0_images_per_record.json

# ② 生成多图数据集（约 1–2 小时，只写 dvm_multi_v1，不碰 dvm_complete_v3）
python prepare.py --config configs/dvm_multi.yaml

# ③ 训练前自检：泄漏必须为 0，批内同组正样本对必须 > 0
python tools/check_multi_prepared.py --root /backup01/caiwang/DVM/dvm_multi_v1 --batch-size 256

# ④ 训练（输出到 runs/tip_multi_v1，不覆盖已有实验）
python train.py --config configs/dvm_multi.yaml
```

`k_max: 4` 是可调的第一顺位：调大 → 每条记录更多正样本、但每轮见的记录更少；调小 → 更接近官方 1:1。`batch_size` 必须 ≥ `k_max`，否则 `GroupBatchSampler` 直接报错。

## 3. 这一步能回答什么、不能回答什么

**能**：多图数据管线是否跑通；同组样本进同一 batch 后，ITC/ITM 的行为如何变化（此时同组图仍被当作负样本，正是要复现的"假负样本"现象）。

**不能**：不能证明多正样本更好——损失还是 `labels = arange(len(image))`。P2 才把 ITC 换成组内全正样本（SupCon 式），P3 才是与 mean-pooling、随机单图、Rand1LH 的对照。所以 P1 单独跑出的指标**不要**写进论文结果表。

## 4. 已知限制

- `GroupBatchSampler.__len__` 依赖当轮打乱顺序，换轮后批数可能相差一两个批次，进度条会略抖；训练步数不受影响。
- 组批后 batch 内记录数变少（同记录多图占位），ITM 的负样本池随之变小，需要和 1:1 基线对齐"每 batch 记录数"再比，否则混淆了两个变量。
- `k_max` 采样发生在 `prepare.py`，一次导出固定一套图；若要做"每轮换图"的增强，得把采样移到 dataset 里（P2 再考虑）。

## 5. bag 样本模式（P1.5，追加）

前面 §1 的做法是**逐行样本**：一行 manifest = 一个（表格行，单张图）对，靠组批让同记录的多行进同一个 batch，再用多正样本损失把它们从负样本里摘出来。

2026-10-22 的讨论后改为**bag 样本**：一条记录 = 一个样本，其全部图（≤`k_max`）装进同一个 bag，表格特征只有一份。

| | 逐行样本（§1） | bag 样本（本节） |
| --- | --- | --- |
| 每轮样本数 | 614,850 | 169,186（与 1:1 相同） |
| 每步记录数 | ≈70（256 张图 ÷ 3.63） | 64（`batch_size: 64` × 平均 3.63 张 ≈ 232 张图） |
| 同记录互相当负 | 会，需要损失里排除 | 结构上不会 |
| 图像聚合 | 无（每张图各自成一个样本） | 平均池化（`TIPBag.bag`） |
| 图像级检索能力 | 保留 | 由 `loss.image_aux_weight` 的图像级辅助项保留 |

选它的理由：一条记录在 batch 里只出现一次，ITC 的对角线天然正确，不需要在损失里做"同组排除"这种额外机制；同时样本数与 1:1 基线完全相同，N 可比。代价是图像被池化，必须靠辅助项保住 TIP 原本的图像级检索能力。

**图少的记录怎么办**：不重复采样，按实际张数装袋（P0.1 实测 96.54% 的记录有 ≥2 张、78.22% 有 ≥4 张，其余记录 bag 会小于 4）。补齐位由 `bag_mask` 排除，不参与编码也不参与平均。

**跑法**（与 §2 共用同一份预处理产物，不用重跑 `prepare.py`）：

```bash
python tools/check_bag_batch.py --config configs/dvm_bag.yaml --batch-size 8   # 先冒烟
python train.py --config configs/dvm_bag.yaml                                   # 输出 runs/tip_bag_v1
```

**注意**：`evaluate.py` 仍按行读取（`DVMDataset`），这对 bag 模型是正确的——`TIPBag` 继承的 `forward` 就是单图前向，图像级检索评测口径不变。

