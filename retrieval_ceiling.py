"""检索天花板：如果有一个「完美」的检索器，补全能到多少。

用一个不可能的判据——直接按「候选在被遮字段上有多准」排序——得到任何检索方法的
上界。它回答的是：图像检索值得继续投入多少？

只在被遮字段上比较（那是我们要补的东西），所以它比任何可部署的检索都强。
"""

import json

import numpy as np
import torch

R = "/backup01/caiwang/TIP/DVM"
NC = 4
KS = (5, 20, 50)


def masked_distance(q, m, gallery, cards):
    """q [Q,17] / m [Q,17] 掩码 / gallery [M,17] → 被遮字段上的距离 [Q,M]。"""
    qn, cn = q[:, NC:], gallery[:, NC:]
    mn = m[:, NC:].float()
    num = (mn * qn**2).sum(1, keepdim=True) - 2 * (mn * qn) @ cn.T + mn @ (cn**2).T
    total = mn.sum(1, keepdim=True).expand(q.shape[0], gallery.shape[0]).clone()
    for j in range(NC):
        qh = torch.zeros(q.shape[0], cards[j], device=q.device)
        qh.scatter_(1, q[:, j].long().unsqueeze(1), 1.0)
        ch = torch.zeros(gallery.shape[0], cards[j], device=gallery.device)
        ch.scatter_(1, gallery[:, j].long().unsqueeze(1), 1.0)
        total -= m[:, j].float()[:, None] * (qh @ ch.T)
    return (num + total) / m.sum(1, keepdim=True).clamp_min(1.0)


def main():
    device = "cuda"
    values = np.load(f"{R}/data/dvm_tip/test_values.npy")
    train = np.load(f"{R}/data/dvm_tip/train_values.npy")
    mask = np.load(f"{R}/results/tip_repro_mcar50/predictions.npz")["mask"]
    meta = json.load(open(f"{R}/data/dvm_tip/metadata.json"))
    cards = meta["cardinalities"]

    q_all = torch.from_numpy(values).to(device)
    m_all = torch.from_numpy(mask).to(device)
    gal = torch.from_numpy(train).to(device)

    n = len(values)
    results = {k: np.zeros((n, 17), dtype=np.float32) for k in KS}
    chunk = 1024
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        d = masked_distance(q_all[lo:hi], m_all[lo:hi], gal, cards)
        kk = max(KS)
        top = d.topk(kk, dim=1, largest=False)
        for k in KS:
            idx = top.indices[:, :k]
            dist = top.values[:, :k]
            w = 1.0 / (dist + 0.1)
            w = w / w.sum(1, keepdim=True)
            vals = gal[idx]                     # [Q,k,17]
            out = torch.zeros(hi - lo, 17, device=device)
            out[:, NC:] = (vals[:, :, NC:] * w[:, :, None]).sum(1)
            for j in range(NC):
                votes = torch.zeros(hi - lo, cards[j], device=device)
                votes.scatter_add_(1, vals[:, :, j].long(), w)
                out[:, j] = votes.argmax(1)
            results[k][lo:hi] = out.cpu().numpy()
        print(f"{hi}/{n}", flush=True)

    def paper(pred):
        se = [((pred[mask[:, j], j] - values[mask[:, j], j]) ** 2).mean() for j in range(NC, 17)]
        return float(np.sqrt(np.mean(se)))

    print("TIP 0.4655 | image-only 0.5462 | image+table-rerank 0.4964")
    for k in KS:
        print(f"oracle retrieval k={k:2d}: {paper(results[k]):.4f}")


if __name__ == "__main__":
    main()
