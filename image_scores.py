"""为每条记录计算它与自己的 k 个邻居之间的图像余弦相似度。

供逐格门控使用：门控之前完全没用图像信号，只用了邻居的表格值。
输出 [N,k] 的相似度，行序与 neighbors/{split}.npz 一致。
"""

import argparse

import numpy as np
import torch

from common import load_model, read_config
from data.dvm import load_metadata, read_split
from retrieve_impute import encode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tip_repro.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--gallery", required=True)
    p.add_argument("--neighbors", required=True, help="neighbors 目录")
    p.add_argument("--split", default="test")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    cfg = read_config(a.config)
    cfg["data"]["sample"] = "first"
    cfg["data"]["num_workers"] = a.num_workers
    meta = load_metadata(cfg["data"]["root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, manifest = read_split(cfg["data"]["root"], a.split)
    nb = np.load(f"{a.neighbors}/{a.split}.npz")["neighbors"][:, : a.k]
    gal = np.load(f"{a.gallery}/feat_itc.npy").astype(np.float32)
    gal = torch.from_numpy(gal).to(device)
    gal = gal / torch.linalg.norm(gal, dim=1, keepdim=True)

    model = load_model(a.checkpoint, cfg, meta).to(device).eval()
    print(f"encoding {len(manifest)} queries", flush=True)
    q = torch.from_numpy(
        encode(model, cfg, manifest["image_npy"].tolist(), cfg["data"]["batch_size"], device)["itc"]
    ).to(device)
    q = q / torch.linalg.norm(q, dim=1, keepdim=True)

    sims = np.zeros((len(nb), a.k), np.float32)
    for lo in range(0, len(nb), 4096):
        hi = min(lo + 4096, len(nb))
        idx = torch.from_numpy(nb[lo:hi].astype(np.int64)).to(device)
        sims[lo:hi] = (q[lo:hi].unsqueeze(1) * gal[idx]).sum(-1).cpu().numpy()
        print(f"{hi}/{len(nb)}", flush=True)

    np.savez_compressed(a.output, sims=sims)
    print(f"done → {a.output}")


if __name__ == "__main__":
    main()
