"""DVM 唯一运行格式：float32 表格、bool 观测掩码、逐图 RGB 像素（.npy 或 .jpg）。"""

from pathlib import Path
import json
import random
import numpy as np
import torch
from PIL import Image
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
    return json.loads((Path(root) / "metadata.json").read_text(encoding="utf-8"))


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
    elif mechanism == "paper":
        # TIP 论文 Table 2 的口径：类别字段整列遮掉（第 585 行 "we masked the
        # categorical data input"），连续字段按 σ 逐单元遮，RMSE 只报连续字段。
        # 这样算出的数值才和论文的 0.3899 / 0.4651 / 0.5055 同表可比。
        nc = len(CATEGORICAL)
        mask = np.zeros(values.shape, bool)
        mask[:, :nc] = True
        continuous = observed.copy()
        continuous[:, :nc] = False
        ids = np.flatnonzero(continuous)
        chosen = rng.choice(ids, round(len(ids) * rate), replace=False)
        mask.reshape(-1)[chosen] = True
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


def build_transforms(d):
    """官方强增强 + 评测 resize；逐行与 bag 两种数据集共用同一套。"""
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


def train_marginals(root, n_fields):
    """ITC 替换值只来自训练集已观测单元，禁止借用验证/测试分布。"""
    train_x, train_obs, _ = read_split(root, "train")
    return [train_x[train_obs[:, j], j] for j in range(n_fields)]


def tabular_inputs(x_row, observed_row, rng, d, marginals, fixed_mask=None):
    """构造一条样本的表格侧张量：input / target / corrupt / mask / missing / natural。

    三种掩码不可混用：natural=真实缺失，mask=人工遮盖且有真值，missing=natural|mask。
    真值与输入不共享存储：target 仅用于监督，input 的隐藏位置清零。"""
    target, obs = np.array(x_row, copy=True), observed_row
    if fixed_mask is None:
        known = np.flatnonzero(obs)
        mask = np.zeros_like(obs)
        mask[rng.choice(known, round(len(known) * d["mask_rate"]), replace=False)] = True
    else:
        mask = fixed_mask
    missing = ~obs | mask
    corrupted = target.copy()
    positions = rng.choice(
        np.flatnonzero(obs), int(obs.sum() * d["corruption_rate"]), replace=False
    )
    for j in positions:
        corrupted[j] = rng.choice(marginals[j])
    values = target.copy()
    values[missing] = 0
    return {
        "input": torch.from_numpy(values),
        "target": torch.from_numpy(target),
        "corrupt": torch.from_numpy(corrupted),
        "mask": torch.from_numpy(mask.copy()),
        "missing": torch.from_numpy(missing),
        "natural": torch.from_numpy(~obs),
    }


def image_source(d, relative):
    """把 manifest 里的 .npy 相对路径解析成真正要读的文件。

    d["image_format"]：npy 只读 .npy；jpg 只读同名 .jpg；auto（默认）优先 .npy，
    不存在就用 .jpg。不预先把 jpg 全转成 npy 时用 jpg/auto，省磁盘。
    """
    path = Path(d["image_root"]) / relative
    fmt = d.get("image_format", "auto")
    if fmt == "npy":
        return path
    jpeg = path.with_suffix(".jpg")
    if fmt == "jpg" or not path.exists():
        return jpeg
    return path


def read_pixels(path):
    """读成 uint8 HWC RGB：.npy 直接映射，图片格式交给 PIL。"""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB"))


def load_image(path, augment, resize, training, d, zero=False):
    """读 uint8 HWC RGB 并存成 [3,H,W] float。

    预训练保留官方强增强；评测只用 resize，以免改变待填的车身颜色。"""
    try:
        image = read_pixels(path)
    except (OSError, ValueError):
        # 上次磁盘写满可能留下半截 .npy；退回同名 jpg，不让整轮训练崩在这里。
        jpeg = Path(path).with_suffix(".jpg")
        if Path(path).suffix == ".npy" and jpeg.exists():
            image = read_pixels(jpeg)
        else:
            raise
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(
            f"{path}: requires uint8 HWC RGB pixels, got {image.shape}, {image.dtype}; inspect source before converting."
        )
    if training and random.random() < d["augmentation_rate"]:
        image = augment(image=image)["image"]
    else:
        image = resize(image=image)["image"]
    tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
    if zero:
        tensor.zero_()
    return tensor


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
        self.augment, self.resize = build_transforms(d)
        if evaluation:
            self.fixed_mask = evaluation_mask(self.x, self.observed, cfg["evaluation"])
        self.marginals = train_marginals(d["root"], self.x.shape[1])
        self.image_indices = np.arange(len(self.x))
        if evaluation and cfg["evaluation"]["image"] == "shuffle":
            rng = np.random.default_rng(cfg["evaluation"]["seed"])
            order = rng.permutation(len(self.x))
            self.image_indices[order] = np.roll(order, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        """按 manifest 的同一行读取图像/表格；target、corrupt、input 各持独立副本。"""
        rng = np.random if self.training else np.random.RandomState(self.d["val_seed"] + i)
        out = tabular_inputs(
            self.x[i],
            self.observed[i],
            rng,
            self.d,
            self.marginals,
            self.fixed_mask[i] if self.evaluation else None,
        )
        out["image"] = load_image(
            image_source(self.d, self.paths[self.image_indices[i]]),
            self.augment,
            self.resize,
            self.training,
            self.d,
            zero=self.evaluation and self.cfg["evaluation"]["image"] == "zero",
        )
        out["index"] = i
        out["adv_id"] = self.adv_ids[i]
        return out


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
        """构建 DataLoader；不丢弃末尾样本，workers=0 时关闭 persistent_workers。"""
        d = self.cfg["data"]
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
        if len(self.train_data) % self.cfg["data"]["batch_size"] == 1:
            raise ValueError("ITM training singleton: choose a batch size with remainder != 1.")
        return self.loader(self.train_data, True)

    def val_dataloader(self):
        if len(self.val_data) % self.cfg["data"]["batch_size"] == 1:
            raise ValueError("ITM validation singleton: choose a batch size with remainder != 1.")
        return self.loader(self.val_data)
