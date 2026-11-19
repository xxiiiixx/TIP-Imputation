"""留出验证：用测试记录上仍然可见的格子，实测「这条记录上检索是否比 TIP 准」。

    base  = 评测掩码（σ=0.5）
    probe = 在可见格里再随机遮 30%
    full  = base ∪ probe

用 full 跑 TIP 与检索，在 probe 格上比较两者；得到的判据用于决定 base 格怎么融合。
评测只看 base 格。
"""

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import load_model, read_config
from data.dvm import evaluation_mask, load_metadata, read_split
from data.tipbag_data import TIPBagDataset, collate_bags
from evaluate import metrics
from retrieve_impute import aggregate_field, encode, field_weight_matrix, per_field_distance

R = "/backup01/caiwang/TIP/DVM"


def tip_predict(cfg, meta, model, device, full_mask):
    ds = TIPBagDataset(cfg, "test", evaluation=True)
    ds.fixed_mask = full_mask
    ds.record_mask = full_mask[ds.heads]
    loader = DataLoader(
        ds, batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"], pin_memory=True, collate_fn=collate_bags,
    )
    offsets = np.cumsum([0] + meta["cardinalities"][:-1])
    out = []
    with torch.no_grad():
        for b in loader:
            cat, num = model.predict_bag(
                b["images"].to(device), b["bag"].to(device),
                b["input"].to(device), b["missing"].to(device),
            )
            cat = cat.argmax(-1) - torch.as_tensor(offsets, device=device)
            out.append(torch.cat([cat, num.squeeze(-1)], 1).cpu().numpy())
    return np.concatenate(out)


def retrieval_predict(cfg, meta, model, device, values, visible, k=20, recall=200, chunk=1024):
    cards = meta["cardinalities"]
    train_values, _, _ = read_split(cfg["data"]["root"], "train")
    gal = torch.from_numpy(
        np.load(f"{R}/gallery/dvm_tip_train/feat_itc.npy").astype(np.float32)
    ).to(device)
    gal = gal / torch.linalg.norm(gal, dim=1, keepdim=True)
    gal_values = torch.from_numpy(train_values).to(device)
    _, adv_code = np.unique(
        np.load(f"{R}/gallery/dvm_tip_train/adv_ids.npy").astype(str), return_inverse=True
    )
    adv_code = torch.from_numpy(adv_code.astype(np.int64)).to(device)
    W = field_weight_matrix(train_values, cards).to(device)

    _, _, manifest = read_split(cfg["data"]["root"], "test")
    query = encode(model, cfg, manifest["image_npy"].tolist(), cfg["data"]["batch_size"], device)
    query = torch.from_numpy(query["itc"]).to(device)
    query = query / torch.linalg.norm(query, dim=1, keepdim=True)

    q_values = torch.from_numpy(values).to(device)
    q_visible = torch.from_numpy(visible).to(device)
    pred = np.zeros((len(values), 17), dtype=np.float32)
    nc = len(cards)
    for lo in range(0, len(values), chunk):
        hi = min(lo + chunk, len(values))
        sim = query[lo:hi] @ gal.T
        rec = sim.topk(min(recall, sim.shape[1]), dim=1).indices
        codes = adv_code[rec]
        n = codes.shape[1]
        prior = torch.tril(torch.ones(n, n, dtype=torch.bool, device=device), -1)
        keep = ~((codes[:, :, None] == codes[:, None, :]) & prior).any(-1)
        dist = per_field_distance(q_values[lo:hi], gal_values[rec], q_visible[lo:hi], W)
        dist = dist.masked_fill(~keep[:, :, None], float("inf"))
        for f in range(17):
            order = dist[..., f].argsort(dim=1)[:, :k]
            d = dist[..., f].gather(1, order)
            w = 1.0 / (d + 0.1)
            vals = gal_values[rec.gather(1, order)][..., f]
            size = cards[f] if f < nc else None
            pred[lo:hi, f] = aggregate_field(vals, w, size).cpu().numpy()
        print(f"retrieval {hi}/{len(values)}", flush=True)
    return pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probe-rate", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--output", default=f"{R}/results/probe_validate")
    a = p.parse_args()

    cfg = read_config("configs/tip_repro.yaml")
    cfg["data"]["sample"] = "first"
    meta = load_metadata(cfg["data"]["root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    values, observed, manifest = read_split(cfg["data"]["root"], "test")

    base = evaluation_mask(values, observed, cfg["evaluation"])
    rng = np.random.default_rng(a.seed)
    visible = observed & ~base
    probe = visible & (rng.random(values.shape) < a.probe_rate)
    full = base | probe
    print(f"base {base.sum()} probe {probe.sum()} full {full.sum()}", flush=True)

    model = load_model(f"{R}/runs/tip_repro/checkpoints/best.ckpt", cfg, meta).to(device).eval()
    p_tip = tip_predict(cfg, meta, model, device, full)
    p_ret = retrieval_predict(cfg, meta, model, device, values, observed & ~full, a.k)

    nc = len(meta["categorical"])
    # 在 probe 的数值格上比较两个方法
    probe_num = probe[:, nc:]
    err_tip = ((p_tip[:, nc:] - values[:, nc:]) ** 2) * probe_num
    err_ret = ((p_ret[:, nc:] - values[:, nc:]) ** 2) * probe_num
    n_probe = probe_num.sum(1)
    gain = (err_tip.sum(1) - err_ret.sum(1)) / np.maximum(n_probe, 1)   # >0 表示检索更好

    # 预测「正式掩码格」上谁更好，检验 probe 判据的相关性
    base_num = base[:, nc:]
    m_tip = ((p_tip[:, nc:] - values[:, nc:]) ** 2) * base_num
    m_ret = ((p_ret[:, nc:] - values[:, nc:]) ** 2) * base_num
    m_gain = (m_tip.sum(1) - m_ret.sum(1)) / np.maximum(base_num.sum(1), 1)

    ok = n_probe >= 2
    corr = float(np.corrcoef(gain[ok], m_gain[ok])[0, 1]) if ok.sum() > 10 else float("nan")
    sign = float(((gain[ok] > 0) == (m_gain[ok] > 0)).mean())
    print(f"records {ok.sum()}  | corr(probe_gain, masked_gain) {corr:.3f}  | sign agreement {sign:.3f}")

    def paper(pred):
        m = metrics(pred, values, base, meta)
        return m["numerical_paper_standardized"]["standardized_rmse"]

    # 逐记录门控：probe 上检索更好就用检索，否则用 TIP
    gated = p_tip.copy()
    use_ret = ok & (gain > 0)
    rows = np.flatnonzero(use_ret)
    gated[rows, nc:] = p_ret[rows, nc:]
    res = {
        "tip": paper(p_tip),
        "retrieval": paper(p_ret),
        "gated_sign": paper(gated),
        "base_cells": int(base.sum()),
        "probe_cells": int(probe.sum()),
        "records_with_probe": int(ok.sum()),
        "corr_probe_vs_masked_gain": corr,
        "sign_agreement": sign,
        "rows_gated_to_retrieval": int(use_ret.sum()),
    }
    print(json.dumps(res, indent=2))

    os.makedirs(a.output, exist_ok=True)
    np.savez_compressed(
        f"{a.output}/preds.npz", p_tip=p_tip, p_ret=p_ret, base=base, probe=probe,
        values=values, gain=gain, m_gain=m_gain, n_probe=n_probe,
    )
    with open(f"{a.output}/metrics.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
