"""多图 bag 数据集：一条记录一个样本，(表格行, ≤k_max 张图)。

与 `data/dvm.py` 的差别只在样本粒度：
  · 单图模式：一行 manifest = 一个样本（一条记录可能占多行，同一记录的多张图互不相识）。
  · bag 模式：一条 adv_id = 一个样本，其所有图装进同一个 bag，表格特征只有一份。

预处理产物完全相同（都用 `prepare.py --multi-image` 生成的 ≤k_max 行/记录），
所以两种模式可以直接读同一个 `data.root`，样本集也完全一致。
"""

from collections import OrderedDict
from pathlib import Path
import random

import albumentations as A
import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from .dvm import evaluation_mask, load_metadata, read_split


def transforms(d):
    """与 `data/dvm.py` 相同的官方强增强；评测只做 resize。"""
    augment = A.Compose(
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
    return augment, A.Resize(d["image_size"], d["image_size"])


class DVMBagDataset(Dataset):
    """一条记录 = 一个样本；返回 [n,3,H,W] 图像、[17] 表格与 n。

    同一记录的各行表格特征相同，因此只用第一行构造表格输入，避免重复采样掩码。
    n 可以小于 k_max：图少的记录不重复采样，池化时按 mask 排除空位。
    """

    def __init__(self, cfg, split, training=False, evaluation=False):
        self.cfg, self.d = cfg, cfg["data"]
        self.x, self.observed, self.manifest = read_split(self.d["root"], split)
        self.training, self.evaluation = training, evaluation
        adv = (
            self.manifest["adv_id"].tolist()
            if "adv_id" in self.manifest.columns
            else self.manifest["sample_id"].tolist()
        )
        groups = OrderedDict()
        for row, key in enumerate(adv):
            groups.setdefault(key, []).append(row)
        self.records = list(groups)
        self.rows = [np.asarray(v) for v in groups.values()]
        self.ids = [self.manifest["sample_id"].iloc[v[0]] for v in groups.values()]
        self.paths = self.manifest["image_npy"].tolist()
        self.sizes = np.array([len(v) for v in self.rows])
        self.augment, self.resize = transforms(self.d)
        if evaluation:
            self.fixed_mask = evaluation_mask(self.x, self.observed, cfg["evaluation"])
        train_x, train_obs, _ = read_split(self.d["root"], "train")
        self.marginals = [train_x[train_obs[:, j], j] for j in range(self.x.shape[1])]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        """读取第 i 条记录：表格向量取首行，图像取该记录在 manifest 里的所有行。"""
        rows = self.rows[i]
        head = rows[0]
        target, obs = self.x[head].copy(), self.observed[head]
        rng = np.random if self.training else np.random.RandomState(self.d["val_seed"] + i)
        if self.evaluation:
            mask = self.fixed_mask[head]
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
        values = target.copy()
        values[missing] = 0

        images = []
        for row in rows:
            path = Path(self.d["image_root"]) / self.paths[row]
            image = np.load(path, allow_pickle=False)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(
                    f"{path}: requires uint8 HWC RGB pixels, got {image.shape}, {image.dtype}; inspect source before converting."
                )
            aug = self.training and random.random() < self.d["augmentation_rate"]
            image = (self.augment if aug else self.resize)(image=image)["image"]
            image = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
            if self.evaluation and self.cfg["evaluation"]["image"] == "zero":
                image.zero_()
            images.append(image)
        return {
            "images": torch.stack(images),
            "input": torch.from_numpy(values),
            "target": torch.from_numpy(target),
            "corrupt": torch.from_numpy(corrupted),
            "mask": torch.from_numpy(mask.copy()),
            "missing": torch.from_numpy(missing),
            "natural": torch.from_numpy(~obs),
            "index": i,
            "adv_id": self.records[i],
        }


def collate_bags(items):
    """把变长 bag 补齐成 [B,n,3,H,W] + bag_mask [B,n]；n = 批内最大张数。"""
    n = max(len(x["images"]) for x in items)
    shape = items[0]["images"].shape[1:]
    images = torch.zeros(len(items), n, *shape)
    bag = torch.zeros(len(items), n, dtype=torch.bool)
    for b, x in enumerate(items):
        k = len(x["images"])
        images[b, :k] = x["images"]
        bag[b, :k] = True
    out = {k: torch.stack([x[k] for x in items]) for k in
           ("input", "target", "corrupt", "mask", "missing", "natural", "index")}
    out["images"], out["bag"] = images, bag
    out["adv_id"] = [x["adv_id"] for x in items]
    return out


class DVMBagDataModule(pl.LightningDataModule):
    """一条记录一个样本，按记录数分批；不再需要组批采样器。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.metadata = load_metadata(cfg["data"]["root"])

    def setup(self, stage=None):
        self.train_data = DVMBagDataset(self.cfg, "train", training=True)
        self.val_data = DVMBagDataset(self.cfg, "val")
        assert len(self.train_data) >= 2 and len(self.val_data) >= 2
        train_ids, val_ids = set(self.train_data.records), set(self.val_data.records)
        assert train_ids.isdisjoint(val_ids), "同一记录的多张图跨 train/val，会泄漏"

    def loader(self, ds, shuffle=False):
        d = self.cfg["data"]
        return DataLoader(
            ds,
            batch_size=d["batch_size"],
            shuffle=shuffle,
            num_workers=d["num_workers"],
            pin_memory=d["pin_memory"],
            persistent_workers=d["num_workers"] > 0,
            collate_fn=collate_bags,
        )

    def train_dataloader(self):
        if len(self.train_data) % self.cfg["data"]["batch_size"] == 1:
            raise ValueError("ITM training singleton: choose a batch size with remainder != 1.")
        return self.loader(self.train_data, True)

    def val_dataloader(self):
        if len(self.val_data) % self.cfg["data"]["batch_size"] == 1:
            raise ValueError("ITM validation singleton: choose a batch size with remainder != 1.")
        return self.loader(self.val_data)
