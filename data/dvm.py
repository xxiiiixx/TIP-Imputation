"""DVM 唯一运行格式：float32 表格、bool 观测掩码、逐图 RGB 像素 .npy。"""

from pathlib import Path
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
import albumentations as A


CATEGORICAL = ["Color", "Bodytype", "Gearbox", "Fuel_type"]
NUMERICAL = [
    "Wheelbase",
    "Height",
    "Width",
    "Length",
    "Adv_year",
    "Adv_month",
    "Reg_year",
    "Runned_Miles",
    "Price",
    "Seat_num",
    "Door_num",
    "Entry_price",
    "Engine_size",
]


def read_split(root, split):
    """读取一个 split，返回 values/observed [N,17] 和按行对齐的 manifest。"""
    root = Path(root)
    x = np.load(root / f"{split}_values.npy", allow_pickle=False)
    observed = np.load(root / f"{split}_observed.npy", allow_pickle=False)
    import pandas as pd

    manifest = pd.read_csv(root / f"{split}_manifest.csv", dtype=str, keep_default_na=False)
    assert len(x) == len(manifest) and x.shape == observed.shape
    assert x.dtype == np.float32 and observed.dtype == bool
    assert np.isfinite(x).all() and manifest["sample_id"].is_unique
    return x, observed, manifest


def load_metadata(root):
    """读取训练集编码词典、数值统计和数据协议，供模型构建与反标准化使用。"""
    return json.loads((Path(root) / "metadata.json").read_text())


def evaluation_mask(values, observed, cfg):
    """values/observed [N,F] → 固定 bool 评测 mask [N,F]。

    True 只落在有真值的位置。MAR 的 anchor 始终可见；MNAR 仅生成器访问真值。
    这与训练时每行固定数量的随机掩码不同，用于已有的缺失机制评测。"""
    rng = np.random.default_rng(cfg["seed"])
    rate, mechanism = cfg["mask_rate"], cfg["mechanism"]
    assert 0 <= rate <= 1
    if mechanism == "column":
        mask = np.zeros_like(observed)
        fields = cfg["fields"] or rng.choice(
            values.shape[1], round(values.shape[1] * rate), replace=False
        )
        mask[:, fields] = True
    elif mechanism == "mcar":
        # 按单元格无放回抽固定数量，只遮盖有真值的位置；与预训练逐行 mask 区分。
        ids = np.flatnonzero(observed)
        mask = np.zeros(values.size, bool)
        mask[rng.choice(ids, round(len(ids) * rate), replace=False)] = True
        mask = mask.reshape(values.shape)
    else:
        if not 0 < rate < 1:
            raise ValueError("MAR/MNAR rates must be strictly between 0 and 1.")
        anchor = cfg["anchor"]
        if mechanism == "mar":
            if not observed[:, anchor].all():
                raise ValueError("MAR anchor must be observed for every evaluated record.")
            signal = np.repeat(values[:, anchor : anchor + 1], values.shape[1], axis=1)
        elif mechanism == "mnar":
            signal = values.copy()
        else:
            raise ValueError(mechanism)
        probability = 1 / (
            1 + np.exp(-np.clip(np.log(rate / (1 - rate)) + cfg["strength"] * signal, -30, 30))
        )
        mask = rng.random(values.shape) < probability
        if mechanism == "mar":
            mask[:, anchor] = False
    return mask & observed


class DVMDataset(Dataset):
    """逐行读取表格与 RGB .npy，返回模型输入、监督目标及三种 mask。

    单样本 image [3,H,W]；其他字段 [17]（index 为整数）。DataLoader 增加 B 维。
    natural=真实缺失，mask=人工遮盖且有真值，missing=natural|mask；三者不可混用。"""

    def __init__(self, cfg, split, training=False, evaluation=False):
        self.cfg, self.d = cfg, cfg["data"]
        self.x, self.observed, self.manifest = read_split(self.d["root"], split)
        self.training, self.evaluation = training, evaluation
        self.paths = self.manifest["image_npy"].tolist()
        self.ids = self.manifest["sample_id"].tolist()
        # 多图模式下同一记录的多行共享 adv_id；单图模式回落为 sample_id。
        self.adv_ids = (
            self.manifest["adv_id"].tolist()
            if "adv_id" in self.manifest.columns
            else self.ids
        )
        d = self.d
        self.augment = A.Compose(
            [
                A.ColorJitter(
                    brightness=d["color_jitter"],
                    contrast=d["color_jitter"],
                    saturation=d["color_jitter"],
                    p=d["color_probability"],
                ),
                A.ToGray(p=d["gray_probability"]),
                A.GaussianBlur(
                    blur_limit=(d["blur_kernel"], d["blur_kernel"]),
                    sigma_limit=tuple(d["blur_sigma"]),
                    p=d["blur_probability"],
                ),
                A.RandomResizedCrop(
                    height=d["image_size"],
                    width=d["image_size"],
                    scale=tuple(d["crop_scale"]),
                    ratio=(0.75, 4 / 3),
                ),
                A.HorizontalFlip(p=d["horizontal_probability"]),
            ]
        )
        self.resize = A.Resize(d["image_size"], d["image_size"])
        if evaluation:
            self.fixed_mask = evaluation_mask(self.x, self.observed, cfg["evaluation"])
        # ITC 替换值只来自训练集已观测单元，禁止借用验证/测试分布。
        train_x, train_obs, _ = read_split(d["root"], "train")
        self.marginals = [train_x[train_obs[:, j], j] for j in range(self.x.shape[1])]
        self.image_indices = np.arange(len(self.x))
        if evaluation and cfg["evaluation"]["image"] == "shuffle":
            rng = np.random.default_rng(cfg["evaluation"]["seed"])
            order = rng.permutation(len(self.x))
            self.image_indices[order] = np.roll(order, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        """按 manifest 的同一行读取图像/表格；target、corrupt、input 各持独立副本。"""
        target, obs = self.x[i].copy(), self.observed[i]
        rng = np.random if self.training else np.random.RandomState(self.d["val_seed"] + i)
        if self.evaluation:
            mask = self.fixed_mask[i]
        else:
            known = np.flatnonzero(obs)
            mask = np.zeros_like(obs)
            mask[rng.choice(known, round(len(known) * self.d["mask_rate"]), replace=False)] = True
        missing = ~obs | mask
        corrupted = target.copy()
        positions = rng.choice(
            np.flatnonzero(obs), int(obs.sum() * self.d["corruption_rate"]), replace=False
        )
        for j in positions:
            corrupted[j] = rng.choice(self.marginals[j])
        # 真值与输入不共享存储：target 仅用于监督，input 的隐藏位置清零。
        values = target.copy()
        values[missing] = 0
        path = Path(self.d["image_root"]) / self.paths[self.image_indices[i]]
        image = np.load(path, allow_pickle=False)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(
                f"{path}: requires uint8 HWC RGB pixels, got {image.shape}, {image.dtype}; inspect source before converting."
            )
        # 预训练保留官方强增强；评测只用 resize，以免改变待填的车身颜色。
        aug = self.training and random.random() < self.d["augmentation_rate"]
        image = (self.augment if aug else self.resize)(image=image)["image"]
        image = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
        if self.evaluation and self.cfg["evaluation"]["image"] == "zero":
            image.zero_()
        return {
            "image": image,
            "input": torch.from_numpy(values),
            "target": torch.from_numpy(target),
            "corrupt": torch.from_numpy(corrupted),
            "mask": torch.from_numpy(mask.copy()),
            "missing": torch.from_numpy(missing),
            "natural": torch.from_numpy(~obs),
            "index": i,
            "adv_id": self.adv_ids[i],
        }


class DVMDataModule(pl.LightningDataModule):
    """Lightning 数据入口：训练打乱、验证顺序读取；保留官方末尾小批次。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.metadata = load_metadata(cfg["data"]["root"])

    def setup(self, stage=None):
        """载入 train/val，并检查广告 ID 不交叉；不在此重新拟合预处理统计。"""
        self.train_data = DVMDataset(self.cfg, "train", training=True)
        self.val_data = DVMDataset(self.cfg, "val")
        assert len(self.train_data) >= 2, "Training requires at least two rows."
        assert len(self.val_data) >= 2, "Validation requires at least two rows."
        train_ids, val_ids = set(self.train_data.ids), set(self.val_data.ids)
        assert train_ids.isdisjoint(val_ids), "Train/validation sample leakage"
        train_adv = set(self.train_data.adv_ids)
        val_adv = set(self.val_data.adv_ids)
        assert train_adv.isdisjoint(val_adv), "同一记录的多张图跨 train/val，会泄漏"

    def loader(self, ds, shuffle=False):
        """构建 DataLoader；不丢弃末尾样本，workers=0 时关闭 persistent_workers。

        多图 + group_sampler 时按记录组批：同一记录的所有图进同一个 batch，
        批内才有同组正样本；单图模式仍走官方 shuffle。
        """
        d = self.cfg["data"]
        if shuffle and d.get("group_sampler"):
            return DataLoader(
                ds,
                batch_sampler=GroupBatchSampler(
                    ds.adv_ids, d["batch_size"], seed=self.cfg["seed"]
                ),
                num_workers=d["num_workers"],
                pin_memory=d["pin_memory"],
                persistent_workers=d["num_workers"] > 0,
            )
        return DataLoader(
            ds,
            batch_size=d["batch_size"],
            shuffle=shuffle,
            num_workers=d["num_workers"],
            pin_memory=d["pin_memory"],
            persistent_workers=d["num_workers"] > 0,
        )

    def train_dataloader(self):
        # 官方保留末尾不足 batch_size 的批次；ITM 单样本批次无法抽取负样本。
        if (
            not self.cfg["data"].get("group_sampler")
            and len(self.train_data) % self.cfg["data"]["batch_size"] == 1
        ):
            raise ValueError("ITM training singleton: choose a batch size with remainder != 1.")
        return self.loader(self.train_data, True)

    def val_dataloader(self):
        if len(self.val_data) % self.cfg["data"]["batch_size"] == 1:
            raise ValueError("ITM validation singleton: choose a batch size with remainder != 1.")
        return self.loader(self.val_data)


class GroupBatchSampler(torch.utils.data.Sampler):
    """按记录组批：同一 adv_id 的所有行放进同一个 batch。

    组间每轮重新打乱；批大小不超过 batch_size，末尾批可能偏小，但不会出现
    只含 1 个样本的批次（ITM 需要批内负样本）。组内顺序沿用 manifest 原序。
    """

    def __init__(self, adv_ids, batch_size, seed=0):
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        groups = {}
        for i, a in enumerate(adv_ids):
            groups.setdefault(a, []).append(i)
        too_big = {a: len(v) for a, v in groups.items() if len(v) > self.batch_size}
        if too_big:
            raise ValueError(
                f"有记录的图像数超过 batch_size：{list(too_big.items())[:3]}；调小 k_max 或加大 batch。"
            )
        self.groups = {a: np.asarray(v) for a, v in groups.items()}
        self.keys = np.asarray(sorted(self.groups))

    def set_epoch(self, epoch):
        """换轮次换顺序；配合 Lightning 的 on_train_epoch_start 调用。"""
        self.epoch = int(epoch)

    def _batches(self, epoch):
        rng = np.random.default_rng(self.seed + int(epoch))
        keys = self.keys.copy()
        rng.shuffle(keys)
        batch, size = [], 0
        for k in keys:
            idx = self.groups[k]
            if batch and size + len(idx) > self.batch_size:
                yield batch
                batch, size = [], 0
            batch.extend(int(x) for x in idx)
            size += len(idx)
        if batch:
            yield batch

    def __iter__(self):
        return iter(self._batches(self.epoch))

    def __len__(self):
        # 批数依赖打乱顺序，按当前轮次模拟；换轮后长度可能相差一两个批次。
        return sum(1 for _ in self._batches(self.epoch))
