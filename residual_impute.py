"""M7.1：邻居残差 —— 不只拿邻居的值，还读「目标与邻居差在哪」。

    pred = 检索基线 + T(Δ特征)
    Δ特征 = 目标与邻居在**可见字段**上的差的加权平均

TabR 的做法是 V_i = y_i + T(k − k_i)：邻居标签 + 特征差。这里把「标签」换成本记录的
检索基线，把 (k − k_i) 换成可见字段上的标准化差。残差是逐格拟合的，val 训练、test 报告。
"""

import argparse
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

R = "/backup01/caiwang/TIP/DVM"
NC = 4


def load(split, ret_run, k=20):
    ret = np.load(f"{R}/results/{ret_run}/predictions_k{k}.npz")
    nb = np.load(f"{R}/neighbors/{split}.npz")
    return (
        ret["targets"], ret["mask"], ret["predictions"], ret["visible"],
        nb["neighbors"][:, :k], nb["distances"][:, :k],
    )


def cell_rows(targets, mask, base, visible, idx, dist, q_values, train_values):
    """被遮数值单元的 X 与残差目标；X 只由可见字段和邻居表构成。"""
    nbr = train_values[idx]                                # [N,k,17] 邻居的表
    w = 1.0 / (dist + 0.1)
    w = w / w.sum(1, keepdims=True)

    # 目标与邻居的差，只在可见字段上非零
    diff = (q_values[:, None, :] - nbr) * visible[:, None, :]  # [N,k,17]
    delta = (diff * w[:, :, None]).sum(1)                      # [N,17]
    delta_abs = np.abs(delta)
    n_vis = visible.sum(1)
    d1, d5 = dist[:, 0], dist[:, :5].mean(1)

    rows, fields = np.where(mask[:, NC:])
    b = base[:, NC:][rows, fields]
    truth = targets[:, NC:][rows, fields]

    X = np.column_stack([
        b, fields, n_vis[rows], d1[rows], d5[rows],
        delta[rows], delta_abs[rows],
    ]).astype(np.float32)
    return {"X": X, "resid": truth - b, "base": b, "truth": truth, "field": fields}


def paper(cell, pred):
    err = (pred - cell["truth"]) ** 2
    sse = np.bincount(cell["field"], weights=err, minlength=13)
    cnt = np.bincount(cell["field"], minlength=13)
    return float(np.sqrt(np.mean(sse / np.maximum(cnt, 1))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--output", default=f"{R}/results/m71_residual")
    a = p.parse_args()

    values = np.load(f"{R}/data/dvm_tip/test_values.npy")
    val_values = np.load(f"{R}/data/dvm_tip/val_values.npy")
    train_values = np.load(f"{R}/data/dvm_tip/train_values.npy")

    cells = {}
    for split, run, v in (
        ("val", "retr_corr_val_mcar50", val_values),
        ("test", "retr_corr_mcar50", values),
    ):
        cells[split] = cell_rows(*load(split, run, a.k), v, train_values)
        print(f"{split}: {len(cells[split]['resid'])} cells", flush=True)

    model = HistGradientBoostingRegressor(
        max_iter=400, max_depth=3, learning_rate=0.05, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, random_state=2022,
    )
    model.fit(cells["val"]["X"], cells["val"]["resid"])

    out = {}
    for split in ("val", "test"):
        c = cells[split]
        corr = model.predict(c["X"])
        out[split] = {
            "base": paper(c, c["base"]),
            "residual": paper(c, c["base"] + corr),
        }
        # 保存修正后的完整预测，供与 TIP 融合使用
        src = f"{R}/results/retr_corr_{'val_' if split == 'val' else ''}mcar50/predictions_k{a.k}.npz"
        arr = np.load(src)
        full = arr["predictions"].copy()
        rows, fields = np.where(arr["mask"][:, NC:])
        full[:, NC:][rows, fields] = c["base"] + corr
        np.savez_compressed(f"{a.output}/{split}_corrected.npz", predictions=full)
        print(
            f"{split}: retrieval {out[split]['base']:.4f} -> +residual {out[split]['residual']:.4f}",
            flush=True,
        )

    os.makedirs(a.output, exist_ok=True)
    with open(f"{a.output}/metrics.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
