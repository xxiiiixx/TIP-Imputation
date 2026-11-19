"""把某个 split 的图编码成检索库（gallery）。

一条记录可以进库一张图，也可以进它的全部视角：

    --per-record first   每记录一张，就是 `dvm_tip` 协议指定的那张（默认，与训练/评测输入同源）
    --per-record all     每记录的全部视角，按官方 Image_table 取，一条 train 记录平均约 6 张

两种图像表示，同一次前向一起产出：

    visual   ResNet50 全局平均池化，2048 维。纯外观，不看表格。
    itc      对比投影 `projector_imaging`，维度随 model.projection_dim。预训练时与表格
             CLS 对齐，空间按"车的属性"组织，预期比 visual 更适合给表格找邻居。

两种都存 fp16（`--dtype float32` 可改），不预归一化——检索端自己决定相似度。
图像走评测预处理（只 resize，不增强），同一张图每次编码结果一致。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from common import load_model, new_output_dir, read_config
from data.dvm import build_transforms, image_source, load_image, load_metadata, read_split
from data.tipbag_data import TIPBagDataset, collate_bags


class ViewImages(Dataset):
    """只读图的多视角列表：返回 [3,H,W] 与下标。"""

    def __init__(self, cfg, relative):
        self.d, self.relative = cfg["data"], relative
        self.augment, self.resize = build_transforms(self.d)

    def __len__(self):
        return len(self.relative)

    def __getitem__(self, i):
        image = load_image(
            image_source(self.d, self.relative[i]), self.augment, self.resize, False, self.d
        )
        return image, i


def multiview_table(cfg, split):
    """按 split 的记录集合，从官方 Image_table 取出每个广告的全部视角。

    返回 DataFrame（adv_id、Genmodel_ID、Image_name、image_npy），只保留图在磁盘上存在的行。
    """
    from prepare import image_relative, read_tables

    _, _, manifest = read_split(cfg["data"]["root"], split)
    adverts = set(manifest["adv_id"])
    images = read_tables(cfg["prepare"]["raw_root"])["images"]
    images["adv_id"] = images["Image_ID"].str.rsplit("$$", n=1).str[0]
    part = images[images["adv_id"].isin(adverts)].copy()
    part["image_npy"] = part["Image_name"].map(image_relative)
    keep = [
        Path(image_source(cfg["data"], rel)).exists() for rel in part["image_npy"].tolist()
    ]
    dropped = int(len(keep) - sum(keep))
    return part[keep].reset_index(drop=True), dropped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tip_repro.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--output", required=True, help="产物目录，必须尚不存在")
    p.add_argument("--per-record", choices=("first", "all"), default="first")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, help="覆盖 data.num_workers")
    p.add_argument("--limit", type=int, help="只处理前 N 条（记录数或图像数），用于冒烟测试")
    p.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    a = p.parse_args()

    cfg = read_config(a.config)
    cfg["data"]["sample"] = "first"
    cfg["data"]["batch_size"] = a.batch_size
    if a.num_workers is not None:
        cfg["data"]["num_workers"] = a.num_workers
    meta = load_metadata(cfg["data"]["root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dropped = 0
    if a.per_record == "all":
        table, dropped = multiview_table(cfg, a.split)
        if a.limit:
            table = table.head(a.limit).reset_index(drop=True)
        relative = table["image_npy"].tolist()
        adv = table["adv_id"].to_numpy()
        genmodel = table["Genmodel_ID"].to_numpy()
        ids = table["Image_name"].to_numpy()
        ds = ViewImages(cfg, relative)
        loader = DataLoader(
            ds,
            batch_size=a.batch_size,
            shuffle=False,
            num_workers=cfg["data"]["num_workers"],
            pin_memory=cfg["data"]["pin_memory"],
        )
    else:
        ds = TIPBagDataset(cfg, a.split, evaluation=True)
        if a.limit:
            ds.records, ds.rows = ds.records[: a.limit], ds.rows[: a.limit]
            ds.heads, ds.ids = ds.heads[: a.limit], ds.ids[: a.limit]
        adv = np.asarray([str(x) for x in ds.records])
        genmodel = np.asarray(
            ds.manifest.iloc[ds.heads]["Genmodel_ID"].astype(str)
            if "Genmodel_ID" in ds.manifest
            else [""] * len(ds)
        )
        ids = np.asarray([str(x) for x in ds.ids])
        loader = DataLoader(
            ds,
            batch_size=a.batch_size,
            shuffle=False,
            num_workers=cfg["data"]["num_workers"],
            pin_memory=cfg["data"]["pin_memory"],
            collate_fn=collate_bags,
        )

    model = load_model(a.checkpoint, cfg, meta).to(device).eval()
    out = new_output_dir(a.output)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    visual, itc = [], []
    dtype = np.float16 if a.dtype == "float16" else np.float32
    start = time.perf_counter()
    with torch.no_grad():
        for step, b in enumerate(loader, 1):
            if a.per_record == "all":
                images = b[0]
            else:
                if not bool(b["bag"][:, 0].all()):
                    raise RuntimeError("有记录的第一格不是真实图像；sample=first 下不该发生")
                images = b["images"][:, 0]
            z, f = model.image(images.to(device, non_blocking=True))
            # 逐批就降到目标精度，40 万张图时能把峰值内存从 ~9 GB 压到 ~3 GB。
            itc.append(z.cpu().numpy().astype(dtype))
            visual.append(f.mean((2, 3)).cpu().numpy().astype(dtype))
            if step % 50 == 0:
                done = sum(len(v) for v in visual)
                rate = done / (time.perf_counter() - start)
                print(f"{done}/{len(ds)}  {rate:.1f}/s", flush=True)

    visual, itc = np.concatenate(visual), np.concatenate(itc)
    if not (len(ids) == len(adv) == len(genmodel) == len(visual) == len(itc) == len(ds)):
        raise RuntimeError(f"数量不一致：{len(ids)} {len(adv)} {len(visual)} {len(itc)} {len(ds)}")
    if not (np.isfinite(visual).all() and np.isfinite(itc).all()):
        raise RuntimeError("特征里有 NaN/Inf")

    np.save(out / "feat_visual.npy", visual)
    np.save(out / "feat_itc.npy", itc)
    # 逐图标识：first 模式是记录的 sample_id，all 模式是官方的 Image_name。
    np.save(out / "sample_ids.npy", np.asarray(ids, dtype=str))
    np.save(out / "adv_ids.npy", np.asarray(adv, dtype=str))
    np.save(out / "genmodel.npy", np.asarray(genmodel, dtype=str))
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "checkpoint": a.checkpoint,
                "split": a.split,
                "per_record": a.per_record,
                "images": len(ids),
                "records": len(set(adv.tolist())),
                "dropped_missing_files": dropped,
                "dims": {"visual": int(visual.shape[1]), "itc": int(itc.shape[1])},
                "dtype": a.dtype,
                "normalized": False,
                "transform": "eval (resize only)",
                "seconds": time.perf_counter() - start,
                "device": str(device),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"done: {len(ids)} images / {len(set(adv.tolist()))} records, {out}")


if __name__ == "__main__":
    main()
