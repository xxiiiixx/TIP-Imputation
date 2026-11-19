"""后处理检索补全：用 train 里相似车辆的表补 test 的缺失单元。

    query = test 记录的图 → 嵌入 → 与 gallery 余弦召回 top-N
    → 只在**可见字段**（有真值且本次没被评测 Mask 遮住）上算距离重排
    → 取前 k → 反距离加权（数值取均值、类别取投票）
    → 写入评测 Mask 的位置，按 TIP 论文口径评分

可见字段不能直接用 `observed`：评测 Mask 遮住的格子对任何方法都不可见，
把它们算进距离等于偷看答案。

`--metric uniform` 所有字段共用一个距离（可见字段等权平均）；
`--metric corr` 每个目标字段各有一个距离，证据字段按与它的相关性加权
（数值—数值用 |Pearson|，类别—类别用 Cramér's V，数值—类别用相关比 η）。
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


def _cramers_v(a, b, ca, cb):
    table = np.zeros((ca, cb))
    np.add.at(table, (a.astype(int), b.astype(int)), 1.0)
    n = table.sum()
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / n
    chi2 = np.where(expected > 0, (table - expected) ** 2 / np.maximum(expected, 1e-12), 0).sum()
    return float(np.sqrt(chi2 / (n * max(min(ca, cb) - 1, 1))))


def _correlation_ratio(num, cat, k):
    """数值对类别：组间方差占总方差的比例开方。"""
    means = np.zeros(k)
    counts = np.zeros(k)
    np.add.at(means, cat.astype(int), num)
    np.add.at(counts, cat.astype(int), 1.0)
    means = np.divide(means, np.maximum(counts, 1))
    between = (counts * (means - num.mean()) ** 2).sum()
    total = ((num - num.mean()) ** 2).sum()
    return float(np.sqrt(between / total)) if total > 0 else 0.0


def field_weight_matrix(values, cardinalities, floor=0.05):
    """W[f,g]：预测字段 f 时，证据字段 g 的权重。对角线置 0，再整体加 floor。"""
    nc = len(cardinalities)
    f = values.shape[1]
    w = np.zeros((f, f))
    for i in range(nc, f):
        for j in range(nc, f):
            if i != j:
                w[i, j] = abs(np.corrcoef(values[:, i], values[:, j])[0, 1])
    for i in range(nc):
        for j in range(nc):
            if i != j:
                w[i, j] = _cramers_v(values[:, i], values[:, j], cardinalities[i], cardinalities[j])
    for i in range(nc, f):
        for j in range(nc):
            v = _correlation_ratio(values[:, i], values[:, j], cardinalities[j])
            w[i, j] = w[j, i] = v
    np.nan_to_num(w, copy=False)
    np.fill_diagonal(w, 0.0)
    return torch.from_numpy(w + floor).float()


def per_field_distance(query, cand, visible, W):
    """[Q,17] / [Q,N,17] → 每个目标字段的距离 [Q,N,17]。

    dist[q,n,f] = Σ_g W[f,g]·vis[q,g]·δ(q,cand;g) / Σ_g W[f,g]·vis[q,g]"""
    per = torch.cat(
        [
            (query[:, None, :4] != cand[..., :4]).float(),
            (query[:, None, 4:] - cand[..., 4:]) ** 2,
        ],
        dim=-1,
    )
    wf = W[None] * visible[:, None].float()  # [Q, F_target, F_evidence]
    num = torch.einsum("qng,qfg->qnf", per, wf)
    den = wf.sum(-1).clamp_min(1e-6)
    return num / den[:, None, :]


def minmax_masked(x, keep):
    """按 query 在候选维度上做 min-max 归一化，只统计保留的候选；被排除的保持 inf。"""
    mask = keep if x.dim() == 2 else keep[:, :, None]
    x = x.masked_fill(~mask, float("inf"))
    lo = x.amin(dim=1, keepdim=True)
    hi = x.amax(dim=1, keepdim=True)
    return (x - lo) / (hi - lo).clamp_min(1e-6)


def table_recall(query, visible, gallery, cards):
    """只用可见字段在整库召回：等权平均距离（类别 0/1，数值标准化平方差）。

    与图像召回对照，用来分离「图能提供候选」这件事到底值多少。
    返回 [Q, M] 距离，越小越像。"""
    nc = len(cards)
    vis = visible.float()
    qn, cn = query[:, nc:], gallery[:, nc:]
    vn = vis[:, nc:]
    num = (
        (vn * qn**2).sum(1, keepdim=True)
        - 2 * (vn * qn) @ cn.T
        + vn @ (cn**2).T
    )
    total = vis[:, :nc].sum(1, keepdim=True).expand(query.shape[0], gallery.shape[0]).clone()
    for j in range(nc):
        qh = torch.zeros(query.shape[0], cards[j], device=query.device)
        qh.scatter_(1, query[:, j].long().unsqueeze(1), 1.0)
        ch = torch.zeros(gallery.shape[0], cards[j], device=gallery.device)
        ch.scatter_(1, gallery[:, j].long().unsqueeze(1), 1.0)
        total -= vis[:, j][:, None] * (qh @ ch.T)
    return (num + total) / vis.sum(1, keepdim=True).clamp_min(1.0)


def aggregate_field(values, weights, size=None):
    """[Q,k] 加权；size=None 时是加权均值（数值），否则是加权投票（类别）。"""
    if size is None:
        return (values * weights).sum(1) / weights.sum(1).clamp_min(1e-12)
    votes = weights.new_zeros(values.shape[0], size)
    votes.scatter_add_(1, values.long(), weights)
    return votes.argmax(1).to(values.dtype)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tip_repro.yaml")
    p.add_argument("--checkpoint", required=True, help="只用来把 query 图编码成检索向量")
    p.add_argument("--gallery", required=True)
    p.add_argument("--signal", choices=("itc", "visual"), default="itc")
    p.add_argument("--metric", choices=("uniform", "corr"), default="uniform")
    p.add_argument(
        "--order", choices=("table", "image"), default="table",
        help="候选排序依据：table=可见字段距离重排，image=沿用图像余弦顺序（不重排）",
    )
    p.add_argument(
        "--recall-source", choices=("image", "table"), default="image",
        help="候选怎么来：image=图像嵌入召回（默认），table=只用可见字段在整库召回",
    )
    p.add_argument(
        "--fuse", type=float, default=None,
        help="图像与表格距离的融合权重 λ：0=纯图像，1=纯表格；缺省即纯表格重排",
    )
    p.add_argument("--split", default="test")
    p.add_argument("--mask-rate", type=float, help="覆盖 evaluation.mask_rate")
    p.add_argument(
        "--mechanism", choices=("mcar", "mar", "mnar", "column", "paper"),
        help="覆盖 evaluation.mechanism；对齐论文用 mcar",
    )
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
    if a.mask_rate is not None:
        cfg["evaluation"]["mask_rate"] = a.mask_rate
    if a.mechanism is not None:
        cfg["evaluation"]["mechanism"] = a.mechanism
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

    if a.recall_source == "table" and (a.order == "image" or a.fuse is not None):
        raise ValueError("--recall-source table 时没有图像分数可用，不能配合 --order image / --fuse")
    gal = None
    if a.recall_source == "image":
        gal = np.load(f"{a.gallery}/feat_{a.signal}.npy").astype(np.float32)
        gal = torch.from_numpy(gal).to(device)
        gal = gal / torch.linalg.norm(gal, dim=1, keepdim=True)
    gal_adv = np.load(f"{a.gallery}/adv_ids.npy").astype(str)
    gal_values = torch.from_numpy(train_values).to(device)
    # 广告代号：召回后同一广告只保留分数最高（位置最靠前）的那一张。
    _, adv_code = np.unique(gal_adv, return_inverse=True)
    adv_code = torch.from_numpy(adv_code.astype(np.int64)).to(device)
    if a.recall < max(a.ks):
        raise ValueError(f"recall={a.recall} 小于最大的 k={max(a.ks)}")

    if a.metric == "uniform":
        W = torch.ones(17, 17)
    else:
        W = field_weight_matrix(train_values, cards).to(device)
    W = W.to(device)

    query = None
    if a.recall_source == "image":
        model = load_model(a.checkpoint, cfg, meta).to(device).eval()
        print(f"encoding {len(manifest)} queries", flush=True)
        emb = encode(model, cfg, manifest["image_npy"].tolist(), cfg["data"]["batch_size"], device)
        query = torch.from_numpy(emb[a.signal]).to(device)
        query = query / torch.linalg.norm(query, dim=1, keepdim=True)

    out = new_output_dir(a.output)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    start = time.perf_counter()
    ks = a.ks
    fields = list(range(17))
    preds = {k: np.zeros_like(values) for k in ks}
    q_values = torch.from_numpy(values).to(device)
    q_visible = torch.from_numpy(visible).to(device)

    for lo in range(0, len(manifest), a.chunk):
        hi = min(lo + a.chunk, len(manifest))
        if a.recall_source == "table":
            d_all = table_recall(q_values[lo:hi], q_visible[lo:hi], gal_values, cards)
            recall = d_all.topk(min(a.recall, d_all.shape[1]), dim=1, largest=False).indices
            sim = None
        else:
            sim = query[lo:hi] @ gal.T
            recall = sim.topk(min(a.recall, sim.shape[1]), dim=1).indices
        # 同一广告只留分数最高（排在最前）的一张：与更靠前的候选比较一次即可。
        codes = adv_code[recall]  # [Q,N]
        n = codes.shape[1]
        prior = torch.tril(torch.ones(n, n, dtype=torch.bool, device=device), -1)
        keep = ~((codes[:, :, None] == codes[:, None, :]) & prior).any(-1)
        if a.order == "image" and a.fuse is None:
            # 不重排：直接沿用图像余弦顺序，距离取 1−cos 以便走同一套加权。
            d_img = (1.0 - sim.gather(1, recall)).clamp_min(0.0)
            dist = d_img[:, :, None].expand(-1, -1, 17)
        else:
            tab = per_field_distance(q_values[lo:hi], gal_values[recall], q_visible[lo:hi], W)
            if a.fuse is None:
                dist = tab
            else:
                # 两种距离量纲不同，先在每条 query 的候选内做 min-max 再线性融合。
                d_img = (1.0 - sim.gather(1, recall)).clamp_min(0.0)
                dist = a.fuse * minmax_masked(tab, keep) + (1 - a.fuse) * minmax_masked(
                    d_img, keep
                )[:, :, None]
        dist = dist.masked_fill(~keep[:, :, None], float("inf"))
        for f in fields:
            order = dist[..., f].argsort(dim=1)
            size = cards[f] if f < nc else None
            for k in ks:
                sel = order[:, :k]
                d = dist[..., f].gather(1, sel)
                w = 1.0 / (d + 0.1)
                vals = gal_values[recall.gather(1, sel)][..., f]
                preds[k][lo:hi, f] = aggregate_field(vals, w, size).cpu().numpy()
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
                "metric": a.metric,
                "order": a.order,
                "recall_source": a.recall_source,
                "fuse": a.fuse,
                "recall": a.recall,
                "split": a.split,
                "evaluation": cfg["evaluation"],
                "records": len(manifest),
                "achieved_mask_rate": float(mask.sum() / observed.sum()),
                "error_metric": "sqrt(mean_k per-field MSE) over the 13 continuous fields",
                "seconds": time.perf_counter() - start,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"done → {out}")


if __name__ == "__main__":
    main()
