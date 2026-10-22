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
