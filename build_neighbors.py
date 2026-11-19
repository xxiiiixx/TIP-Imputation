"""为每条记录缓存 top-k 邻居，供证据 token 训练与评测使用。

召回和重排与 retrieve_impute 一致：图像余弦 top-`recall` → 同广告去重 →
在**可见字段**（有真值且未被掩码遮住）上算平均距离。这里用 uniform 度量：
一个邻居集合服务全部字段，因为它要作为一组证据 token 共享。

train 记录本身在库里，算距离前把自身置为 -inf，否则会把自己的答案当邻居。
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from common import load_model, read_config
from data.dvm import evaluation_mask, load_metadata, read_split
from retrieve_impute import encode, per_field_distance


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tip_repro.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--gallery", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--k", type=int, default=20, help="每个记录缓存多少个邻居")
    p.add_argument("--recall", type=int, default=200)
    p.add_argument("--mask-rate", type=float)
    p.add_argument("--mechanism", default=None)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--output", required=True, help="输出 .npz 路径")
    a = p.parse_args()

    cfg = read_config(a.config)
    cfg["data"]["sample"] = "first"
    if a.num_workers is not None:
        cfg["data"]["num_workers"] = a.num_workers
    if a.mask_rate is not None:
        cfg["evaluation"]["mask_rate"] = a.mask_rate
    if a.mechanism is not None:
        cfg["evaluation"]["mechanism"] = a.mechanism
    meta = load_metadata(cfg["data"]["root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    values, observed, manifest = read_split(cfg["data"]["root"], a.split)
    mask = evaluation_mask(values, observed, cfg["evaluation"])
    visible = observed & ~mask

    train_values, train_observed, _ = read_split(cfg["data"]["root"], "train")
    if not train_observed.all():
        raise RuntimeError("train 有未观测的格子")
    gal_ids = np.load(f"{a.gallery}/sample_ids.npy").astype(str)
    train_ids = read_split(cfg["data"]["root"], "train")[2]["sample_id"].to_numpy(dtype=str)
    if not np.array_equal(gal_ids, train_ids):
        raise RuntimeError("库的行序与 train manifest 不一致，邻居下标会错位")

    gal = torch.from_numpy(np.load(f"{a.gallery}/feat_itc.npy").astype(np.float32)).to(device)
    gal = gal / torch.linalg.norm(gal, dim=1, keepdim=True)
    gal_values = torch.from_numpy(train_values).to(device)
    _, adv_code = np.unique(np.load(f"{a.gallery}/adv_ids.npy").astype(str), return_inverse=True)
    adv_code = torch.from_numpy(adv_code.astype(np.int64)).to(device)
    W = torch.ones(17, 17, device=device)

    model = load_model(a.checkpoint, cfg, meta).to(device).eval()
    print(f"encoding {len(manifest)} queries", flush=True)
    emb = encode(model, cfg, manifest["image_npy"].tolist(), cfg["data"]["batch_size"], device)
    query = torch.from_numpy(emb["itc"]).to(device)
    query = query / torch.linalg.norm(query, dim=1, keepdim=True)

    out = Path(a.output)
    if out.exists():
        raise FileExistsError(f"{out} 已存在，换一个路径")
    out.parent.mkdir(parents=True, exist_ok=True)

    n = len(manifest)
    k = min(a.k, a.recall)
    neighbors = np.zeros((n, k), np.int32)
    distances = np.zeros((n, k), np.float32)
    q_values = torch.from_numpy(values).to(device)
    q_visible = torch.from_numpy(visible).to(device)

    for lo in range(0, n, a.chunk):
        hi = min(lo + a.chunk, n)
        sim = query[lo:hi] @ gal.T
        if a.split == "train":
            # 1:1 库与 train manifest 行序一致，自身就是同一个下标。
            sim[torch.arange(hi - lo, device=device), torch.arange(lo, hi, device=device)] = -1e4
        recall = sim.topk(min(a.recall, sim.shape[1]), dim=1).indices
        codes = adv_code[recall]
        m = codes.shape[1]
        prior = torch.tril(torch.ones(m, m, dtype=torch.bool, device=device), -1)
        keep = ~((codes[:, :, None] == codes[:, None, :]) & prior).any(-1)
        dist = per_field_distance(q_values[lo:hi], gal_values[recall], q_visible[lo:hi], W)[..., 0]
        dist = dist.masked_fill(~keep, float("inf"))
        best = dist.topk(k, dim=1, largest=False)
        neighbors[lo:hi] = recall.gather(1, best.indices).cpu().numpy()
        distances[lo:hi] = best.values.cpu().numpy()
        print(f"{hi}/{n}", flush=True)

    np.savez_compressed(
        a.output,
        neighbors=neighbors,
        distances=distances,
        sample_ids=manifest["sample_id"].to_numpy(dtype=str),
        meta=np.array(
            [
                f"split={a.split}",
                f"k={k}",
                f"recall={a.recall}",
                f"mask_rate={cfg['evaluation']['mask_rate']}",
                f"mechanism={cfg['evaluation']['mechanism']}",
                f"gallery={a.gallery}",
            ]
        ),
    )
    print(f"done → {a.output}")


if __name__ == "__main__":
    main()
