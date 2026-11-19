"""M7.0：逐格门控 —— 用可见信息预测每个被遮数值单元该信 TIP 多少。

    pred = (1 − g) · TIP + g · 检索

g 不拟合「谁更准」（分类会被大分歧样本带偏），而是拟合按 MSE 最优的混合权重

    g* = (p_tip − y) / (p_tip − p_ret)，截断到 [0,1]

再用小 GBM 从**推理时可得的特征**去逼近它。val 拟合、test 报告。
"""

import argparse
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

R = "/backup01/caiwang/TIP/DVM"
NC = 4
FEATURES = [
    "n_visible", "field", "d1", "d5", "eff_n",
    "nbr_std", "nbr_wstd", "tip", "retr", "gap",
]


def load(split, tip_run, ret_run, k=20, neighbors_dir=None):
    tip = np.load(f"{R}/results/{tip_run}/predictions.npz")
    ret = np.load(f"{R}/results/{ret_run}/predictions_k{k}.npz")
    nb = np.load(f"{neighbors_dir or f'{R}/neighbors'}/{split}.npz")
    return (
        tip["targets"], tip["mask"], tip["predictions"],
        ret["predictions"], nb["neighbors"][:, :k], nb["distances"][:, :k],
    )


def cell_features(targets, mask, p_tip, p_ret, idx, dist, train_values):
    """被遮数值单元的 X、最优权重 g*，以及评测要用的真值与两个预测。"""
    nbr = train_values[idx][:, :, NC:]                     # [N,k,13]
    w = 1.0 / (dist + 0.1)
    w = w / w.sum(1, keepdims=True)
    wmean = (nbr * w[:, :, None]).sum(1)
    wstd = np.sqrt(((nbr - wmean[:, None, :]) ** 2 * w[:, :, None]).sum(1))
    nbr_std = nbr.std(1)
    eff_n = 1.0 / (w**2).sum(1)
    d1, d5 = dist[:, 0], dist[:, :5].mean(1)
    n_vis = (~mask[:, NC:]).sum(1)

    rows, fields = np.where(mask[:, NC:])
    tip = p_tip[:, NC:][rows, fields]
    ret = p_ret[:, NC:][rows, fields]
    truth = targets[:, NC:][rows, fields]

    gap = tip - ret
    g = np.full_like(tip, 0.5)
    nz = np.abs(gap) > 1e-6
    g[nz] = np.clip((tip[nz] - truth[nz]) / gap[nz], 0.0, 1.0)

    X = np.column_stack([
        n_vis[rows], fields, d1[rows], d5[rows], eff_n[rows],
        nbr_std[rows, fields], wstd[rows, fields], tip, ret, np.abs(gap),
    ]).astype(np.float32)
    return {"X": X, "g": g, "truth": truth, "tip": tip, "retr": ret, "field": fields}


def paper(cell):
    """把逐单元误差按字段聚合成论文口径。"""
    def score(err):
        sse = np.bincount(cell["field"], weights=err, minlength=13)
        cnt = np.bincount(cell["field"], minlength=13)
        return float(np.sqrt(np.mean(sse / np.maximum(cnt, 1))))
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tip-val", default="tip_repro_val_mcar50")
    p.add_argument("--ret-val", default="retr_corr_val_mcar50")
    p.add_argument("--tip-test", default="tip_repro_mcar50")
    p.add_argument("--ret-test", default="retr_corr_mcar50")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--neighbors-dir", default=None)
    p.add_argument("--output", default=f"{R}/results/m70_gate")
    a = p.parse_args()

    train_values = np.load(f"{R}/data/dvm_tip/train_values.npy")
    cells = {}
    for split, tip_run, ret_run in (
        ("val", a.tip_val, a.ret_val),
        ("test", a.tip_test, a.ret_test),
    ):
        cells[split] = cell_features(
            *load(split, tip_run, ret_run, a.k, a.neighbors_dir), train_values
        )
        print(f"{split}: {len(cells[split]['g'])} masked numeric cells", flush=True)

    model = HistGradientBoostingRegressor(
        max_iter=300, max_depth=3, learning_rate=0.05, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, random_state=2022,
    )
    model.fit(cells["val"]["X"], cells["val"]["g"])

    out = {}
    for split in ("val", "test"):
        c = cells[split]
        score = paper(c)
        g_hat = np.clip(model.predict(c["X"]), 0.0, 1.0)
        err = {
            "tip": (c["tip"] - c["truth"]) ** 2,
            "retrieval": (c["retr"] - c["truth"]) ** 2,
            "gate": ((1 - g_hat) * c["tip"] + g_hat * c["retr"] - c["truth"]) ** 2,
            "oracle_cell": np.minimum(
                (c["tip"] - c["truth"]) ** 2, (c["retr"] - c["truth"]) ** 2
            ),
        }
        out[split] = {k: score(v) for k, v in err.items()}
        print(
            f"{split}: TIP {out[split]['tip']:.4f}  retr {out[split]['retrieval']:.4f}"
            f"  gate {out[split]['gate']:.4f}  oracle {out[split]['oracle_cell']:.4f}",
            flush=True,
        )

    base, gate, orc = out["test"]["tip"], out["test"]["gate"], out["test"]["oracle_cell"]
    gain = (base - gate) / base
    capture = (base - gate) / max(base - orc, 1e-9)
    print(f"test gain vs TIP {100 * gain:.1f}%  | oracle capture {100 * capture:.1f}%")

    os.makedirs(a.output, exist_ok=True)
    with open(f"{a.output}/metrics.json", "w") as f:
        json.dump(
            {
                "results": out,
                "gain_vs_tip": gain,
                "oracle_capture": capture,
                "k": a.k,
                "features": FEATURES,
                "model": "HistGradientBoostingRegressor(300, depth=3, lr=0.05)",
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
