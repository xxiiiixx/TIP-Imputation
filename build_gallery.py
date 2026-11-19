"""把 train 的图编码成检索库（gallery）。

每条记录一张图（`data.sample=first`），编码成两种表示：

    visual   ResNet50 全局平均池化，2048 维。纯外观，不受表格监督影响。
    itc      对比投影 `projector_imaging`，512 维。预训练时与表格 CLS 对齐，
             预期会按车型/车身类型聚类。

两种都存 fp16（`--dtype float32` 可改）。检索端自己做 L2 归一化后算余弦，
产物里不预归一化，便于换相似度。

图像走评测预处理（只 resize，不增强），保证同一张图每次编码结果一致。
"""

import argparse
import json
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from common import load_model, new_output_dir, read_config
from data.dvm import load_metadata
from data.tipbag_data import TIPBagDataset, collate_bags


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tip_repro.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--output", required=True, help="产物目录，必须尚不存在")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, help="覆盖 data.num_workers")
    p.add_argument("--limit", type=int, help="只编码前 N 条，用于冒烟测试")
    p.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    a = p.parse_args()

    cfg = read_config(a.config)
    cfg["data"]["sample"] = "first"
    cfg["data"]["batch_size"] = a.batch_size
    if a.num_workers is not None:
        cfg["data"]["num_workers"] = a.num_workers
    meta = load_metadata(cfg["data"]["root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = TIPBagDataset(cfg, a.split, evaluation=True)
    if a.limit:
        ds.records = ds.records[: a.limit]
        ds.rows, ds.heads = ds.rows[: a.limit], ds.heads[: a.limit]
        ds.ids = ds.ids[: a.limit]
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

    visual, itc, ids, adv, genmodel = [], [], [], [], []
    start = time.perf_counter()
    with torch.no_grad():
        for step, b in enumerate(loader, 1):
            if not bool(b["bag"][:, 0].all()):
                raise RuntimeError("有记录的第一格不是真实图像；sample=first 下不该发生")
            z, f = model.image(b["images"][:, 0].to(device, non_blocking=True))
            itc.append(z.cpu().numpy())
            visual.append(f.mean((2, 3)).cpu().numpy())
            ids.extend(ds.ids[i] for i in b["index"].tolist())
            adv.extend(b["adv_id"])
            if step % 20 == 0:
                done = sum(len(v) for v in visual)
                rate = done / (time.perf_counter() - start)
                print(f"{done}/{len(ds)}  {rate:.1f} rec/s", flush=True)

    dtype = np.float16 if a.dtype == "float16" else np.float32
    visual = np.concatenate(visual).astype(dtype)
    itc = np.concatenate(itc).astype(dtype)
    if not (len(ids) == len(adv) == len(visual) == len(itc) == len(ds)):
        raise RuntimeError(f"数量不一致：{len(ids)} {len(adv)} {len(visual)} {len(itc)} {len(ds)}")
    if not (np.isfinite(visual).all() and np.isfinite(itc).all()):
        raise RuntimeError("特征里有 NaN/Inf")

    genmodel = ds.manifest.iloc[ds.heads]["Genmodel_ID"].to_numpy() if "Genmodel_ID" in ds.manifest else np.array([""] * len(ids))
    np.save(out / "feat_visual.npy", visual)
    np.save(out / "feat_itc.npy", itc)
    np.save(out / "sample_ids.npy", np.asarray(ids, dtype=str))
    np.save(out / "adv_ids.npy", np.asarray(adv, dtype=str))
    np.save(out / "genmodel.npy", np.asarray(genmodel, dtype=str))
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "checkpoint": a.checkpoint,
                "split": a.split,
                "sample": cfg["data"]["sample"],
                "records": len(ids),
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
    print(f"done: {len(ids)} records, visual {visual.shape}, itc {itc.shape}, {out}")


if __name__ == "__main__":
    main()
