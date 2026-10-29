"""一条记录 = 一个样本：(一行表格, 1..k_max 张图)。

样本按 `adv_id` 切，不按 manifest 行切——同一记录的多张图必须同时出现在一个样本里，
否则 ITC 会把"同一辆车的另一个朝向"当成负样本。

    batch = next(iter(loader))
    batch["images"]  # [B, n, 3, H, W]，n 是本批内最大的袋
    batch["bag"]     # [B, n] bool，False 是补齐位（图少的记录不重复采样）

官方一图一表就是 n 恒为 1 的特例：`data.sample: first` + 1:1 预处理产物。
"""

from collections import OrderedDict

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from .dvm import (
    build_transforms,
    evaluation_mask,
    image_source,
    load_image,
    load_metadata,
    read_split,
    tabular_inputs,
    train_marginals,
)
from tipbag_eval import sample_mode


class TIPBagDataset(Dataset):
    """一条记录 = 一个样本；返回 [n,3,H,W] 图像、[17] 表格与 n。

    同一记录的各行表格特征相同，因此只用第一行构造表格输入，避免重复采样掩码。
    n 可以小于 k_max：图少的记录不重复采样，池化时按 mask 排除空位。
    """

    def __init__(self, cfg, split, training=False, evaluation=False):
        self.cfg, self.d = cfg, cfg["data"]
        self.x, self.observed, self.manifest = read_split(self.d["root"], split)
        self.training, self.evaluation = training, evaluation
        # 档位在构造时定死并校验：拼错的名字不能静默变成 all。
        self.mode = sample_mode(self.d.get("sample"))
        if evaluation and cfg["evaluation"]["image"] == "shuffle":
            # 逐行数据集靠轮换别的记录的图来 shuffle；bag 没有这条通路。
            # 静默忽略会让"shuffle 消融"悄悄等于 normal，所以直接报错。
            raise NotImplementedError("evaluation.image=shuffle 尚未在 bag 数据集实现")
        adv = (
            self.manifest["adv_id"].tolist()
            if "adv_id" in self.manifest.columns
            else self.manifest["sample_id"].tolist()
        )
        if "adv_id" not in self.manifest.columns and self.manifest["sample_id"].str.contains(
            "$$", regex=False
        ).any():
            # sample_id 形如 Adv_ID$$Image_name：缺 adv_id 列就会退化成"一行一个样本"，
            # 那正是这轮重构要消灭的 3.63× 重复，不能在无告警的情况下复活。
            raise ValueError("多图产物缺 adv_id 列；请用当前 prepare.py 重新生成")
        groups = OrderedDict()
        for row, key in enumerate(adv):
            groups.setdefault(key, []).append(row)
        self.records = list(groups)
        self.rows = [np.asarray(v) for v in groups.values()]
        self.heads = np.asarray([v[0] for v in self.rows])
        self.ids = [self.manifest["sample_id"].iloc[v[0]] for v in groups.values()]
        self.paths = self.manifest["image_npy"].tolist()
        self.sizes = np.array([len(v) for v in self.rows])
        self.augment, self.resize = build_transforms(self.d)
        # 逐记录视图：同一记录各行的表格特征相同，评测时用首行代表该记录。
        self.record_x = self.x[self.heads]
        self.record_observed = self.observed[self.heads]
        self.record_mask = None
        if evaluation:
            self.fixed_mask = evaluation_mask(self.x, self.observed, cfg["evaluation"])
            self.record_mask = self.fixed_mask[self.heads]
        self.marginals = train_marginals(self.d["root"], self.x.shape[1])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        """读取第 i 条记录：表格向量取首行，图像取该记录在 manifest 里的所有行。

        `data.sample` 控制装进 bag 的张数，用于 S3 三档对照：
          all    全部图（默认，均值池化）
          first  只用首图（与 1:1 基线同一张，样本集也完全一致）
          random 每步随机抽一张（Rand1LH 式；评测时固定用首图以保证可复现）
        """
        rows = self.rows[i]
        head = rows[0]
        mode = self.mode
        if mode == "first" or (mode == "random" and not self.training):
            rows = rows[:1]
        elif mode == "random":
            rows = np.asarray([rows[int(np.random.randint(len(rows)))]])
        rng = np.random if self.training else np.random.RandomState(self.d["val_seed"] + i)
        out = tabular_inputs(
            self.x[head],
            self.observed[head],
            rng,
            self.d,
            self.marginals,
            self.fixed_mask[head] if self.evaluation else None,
        )
        zero = self.evaluation and self.cfg["evaluation"]["image"] == "zero"
        images = [
            load_image(
                image_source(self.d, self.paths[row]),
                self.augment,
                self.resize,
                self.training,
                self.d,
                zero=zero,
            )
            for row in rows
        ]
        out["images"] = torch.stack(images)
        out["index"] = i
        out["adv_id"] = self.records[i]
        return out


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
           ("input", "target", "corrupt", "mask", "missing", "natural")}
    out["index"] = torch.tensor([int(x["index"]) for x in items], dtype=torch.long)
    out["images"], out["bag"] = images, bag
    out["adv_id"] = [x["adv_id"] for x in items]
    return out


class TIPBagDataModule(pl.LightningDataModule):
    """一条记录一个样本，按记录数分批；不再需要组批采样器。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.metadata = load_metadata(cfg["data"]["root"])

    def setup(self, stage=None):
        self.train_data = TIPBagDataset(self.cfg, "train", training=True)
        self.val_data = TIPBagDataset(self.cfg, "val")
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
