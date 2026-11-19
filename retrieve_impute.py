"""后处理检索补全：用 train 里相似车辆的表补 test 的缺失单元。

    query = test 记录的图 → itc 嵌入 → 与 gallery 余弦召回 top-N
    → 只在**可见字段**（有真值且本次没被评测 Mask 遮住）上算距离重排
    → 取前 k → 反距离加权（数值取均值、类别取投票）
    → 写入评测 Mask 的位置，按 TIP 论文口径评分

可见字段不能直接用 `observed`：评测 Mask 遮住的格子对任何方法都不可见，
把它们算进距离等于偷看答案。
"""

import argparse
import json
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from common import load_model, new_output_dir, read_config
from data.dvm import (
    build_transforms,
    evaluation_mask,
    image_source,
    load_image,
    load_metadata,
    read_split,
)
from evaluate import metrics


class QueryImages(Dataset):
    """按 manifest 顺序返回 [3,H,W]；一条记录一张图。"""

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


def encode(model, cfg, relative, batch_size, device):
    loader = DataLoader(
        QueryImages(cfg, relative),
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
    )
    out = {"itc": [], "visual": []}
    with torch.no_grad():
        for step, (images, _) in enumerate(loader, 1):
            z, f = model.image(images.to(device, non_blocking=True))
            out["itc"].append(z.cpu().numpy())
            out["visual"].append(f.mean((2, 3)).cpu().numpy())
            if step % 50 == 0:
                print(f"encode {step * batch_size}/{len(loader.dataset)}", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}


def field_distance(query, cand, visible, nc):
    """[Q,17] / [Q,N,17] → 每对的平均字段距离 [Q,N]。只算 visible 的字段。

    数值用标准化值的平方差，类别用 0/1 不等；两者在同一尺度上取平均。"""
    num = (query[:, None, nc:] - cand[..., nc:]) ** 2
    cat = (query[:, None, :nc] != cand[..., :nc]).float()
    per = torch.cat([cat, num], dim=-1)
    w = visible[:, None, :].float()
    return (per * w).sum(-1) / w.sum(-1).clamp_min(1.0)


def aggregate(cand_values, weights, cardinalities, nc):
    """加权融合：[Q,k,17] + [Q,k] → 预测 [Q,17]。数值取加权均值，类别取加权投票。"""
    q, k = weights.shape
    out = weights.new_zeros(q, cand_values.shape[-1])
    wsum = weights.sum(1).clamp_min(1e-12)
    out[:, nc:] = (cand_values[..., nc:] * weights[..., None]).sum(1) / wsum[:, None]
    for j, size in enumerate(cardinalities):
        votes = weights.new_zeros(q, size)
        votes.scatter_add_(1, cand_values[..., j].long(), weights)
        out[:, j] = votes.argmax(1).to(out.dtype)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tip_repro.yaml")
    p.add_argument("--checkpoint", required=True, help="只用来把 query 图编码成检索向量")
    p.add_argument("--gallery", required=True)
    p.add_argument("--signal", choices=("itc", "visual"), default="itc")
    p.add_argument("--split", default="test")
    p.add_argument("--recall", type=int, default=200, help="图像召回深度，之后才重排")
    p.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10, 20, 50])
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--limit", type=int, help="只评前 N 条，用于冒烟测试")
    p.add_argument("--output", required=True)
    a = p.parse_args()

    cfg = read_config(a.config)
    cfg["data"]["sample"] = "first"
    if a.num_workers is not None:
        cfg["data"]["num_workers"] = a.num_workers
    meta = load_metadata(cfg["data"]["root"])
    nc = len(meta["categorical"])
    cards = meta["cardinalities"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    values, observed, manifest = read_split(cfg["data"]["root"], a.split)
    mask = evaluation_mask(values, observed, cfg["evaluation"])
    visible = observed & ~mask
    if a.limit:
        values, observed, visible, mask = (x[: a.limit] for x in (values, observed, visible, mask))
        manifest = manifest.head(a.limit)

    train_values, train_observed, _ = read_split(cfg["data"]["root"], "train")
    if not train_observed.all():
        raise RuntimeError("train 有未观测的格子；检索库要求邻居的表是完整的")

    gal = np.load(f"{a.gallery}/feat_{a.signal}.npy").astype(np.float32)
    gal = torch.from_numpy(gal).to(device)
    gal = gal / torch.linalg.norm(gal, dim=1, keepdim=True)
    gal_adv = np.load(f"{a.gallery}/adv_ids.npy").astype(str)
    gal_values = torch.from_numpy(train_values).to(device)
    if a.recall < max(a.ks):
        raise ValueError(f"recall={a.recall} 小于最大的 k={max(a.ks)}")

    model = load_model(a.checkpoint, cfg, meta).to(device).eval()
    print(f"encoding {len(manifest)} queries", flush=True)
    emb = encode(model, cfg, manifest["image_npy"].tolist(), cfg["data"]["batch_size"], device)
    query = torch.from_numpy(emb[a.signal]).to(device)
    query = query / torch.linalg.norm(query, dim=1, keepdim=True)

    out = new_output_dir(a.output)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    start = time.perf_counter()
    ks = a.ks
    preds = {k: np.zeros_like(values) for k in ks}
    q_values = torch.from_numpy(values).to(device)
    q_visible = torch.from_numpy(visible).to(device)

    for lo in range(0, len(manifest), a.chunk):
        hi = min(lo + a.chunk, len(manifest))
        sim = query[lo:hi] @ gal.T
        recall = sim.topk(min(a.recall, sim.shape[1]), dim=1).indices
        # 同一广告只留分数最高的一张
        keep = torch.ones_like(recall, dtype=torch.bool)
        for r in range(recall.shape[0]):
            _, first = np.unique(gal_adv[recall[r].cpu().numpy()], return_index=True)
            keep[r] = False
            keep[r, torch.from_numpy(np.sort(first)).to(device)] = True
        dist = field_distance(
            q_values[lo:hi], gal_values[recall], q_visible[lo:hi], nc
        )
        dist = dist.masked_fill(~keep, float("inf"))
        order = dist.argsort(dim=1)
        for k in ks:
            sel = order[:, :k]
            d = dist.gather(1, sel)
            weights = 1.0 / (d + 0.1)
            cand = gal_values[recall.gather(1, sel)]
            preds[k][lo:hi] = aggregate(cand, weights, cards, nc).cpu().numpy()
        if lo % (a.chunk * 10) == 0:
            print(f"{hi}/{len(manifest)}  {time.perf_counter() - start:.0f}s", flush=True)

    result = {}
    for k in ks:
        m = metrics(preds[k], values, mask, meta)
        result[k] = {
            "numerical_paper_standardized": m["numerical_paper_standardized"],
            "numerical_macro_standardized": m["numerical_macro_standardized"],
            "categorical_macro_over_fields": m["categorical_macro_over_fields"],
        }
        print(f"k={k:3d}  paper {m['numerical_paper_standardized']['standardized_rmse']:.4f}", flush=True)
        np.savez_compressed(
            out / f"predictions_k{k}.npz",
            predictions=preds[k],
            targets=values,
            mask=mask,
            visible=visible,
            sample_ids=manifest["sample_id"].to_numpy(dtype=str),
        )

    (out / "metrics.json").write_text(
        json.dumps(
            {
                "by_k": {str(k): v for k, v in result.items()},
                "gallery": a.gallery,
                "signal": a.signal,
                "recall": a.recall,
                "split": a.split,
                "evaluation": cfg["evaluation"],
                "records": len(manifest),
                "achieved_mask_rate": float(mask.sum() / observed.sum()),
                "metric": "sqrt(mean_k per-field MSE) over the 13 continuous fields",
                "seconds": time.perf_counter() - start,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"done → {out}")


if __name__ == "__main__":
    main()
