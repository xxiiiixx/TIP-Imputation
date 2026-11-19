"""证据数据集：在一条记录的样本上附上缓存好的邻居（M6）。"""

import numpy as np
import torch

from .tipbag_data import TIPBagDataset, collate_bags


class EvidenceDataset(TIPBagDataset):
    """邻居的图特征与表值按 `neighbors.npz` 的下标取，不重新读图。

    库与 train manifest 行序一致（build_neighbors 会校验），所以邻居下标直接
    索引 train_values 与 gallery 的 feat_visual。
    """

    def __init__(self, cfg, split, neighbors, gallery, k=5, training=False,
                 evaluation=False, contaminate=0.0):
        super().__init__(cfg, split, training=training, evaluation=evaluation)
        cached = np.load(neighbors)
        self.neighbors = cached["neighbors"][:, :k]
        self.distances = np.log1p(cached["distances"][:, :k]).astype(np.float32)
        self.train_values = np.load(f"{cfg['data']['root']}/train_values.npy")
        # mmap：多个 DataLoader worker 共享同一份页，不各复制 289 MB。
        self.gal_visual = np.load(f"{gallery}/feat_visual.npy", mmap_mode="r")
        self.contaminate = contaminate

    def __getitem__(self, i):
        out = super().__getitem__(i)
        rows = self.neighbors[i]
        dist = self.distances[i]
        if self.training and self.contaminate > 0:
            # 邻居污染：随机换成库里任意一条记录，距离置为该行最大，作为负样本
            rows = rows.copy()
            dist = dist.copy()
            draw = np.random.rand(len(rows)) < self.contaminate
            for j in np.flatnonzero(draw):
                rows[j] = np.random.randint(len(self.train_values))
                dist[j] = dist.max()
        out["ev_values"] = torch.from_numpy(self.train_values[rows])
        out["ev_visual"] = torch.from_numpy(np.asarray(self.gal_visual[rows], dtype=np.float32))
        out["ev_dist"] = torch.from_numpy(dist)
        return out


def collate_evidence(items):
    out = collate_bags(items)
    out["ev_values"] = torch.stack([x["ev_values"] for x in items])
    out["ev_visual"] = torch.stack([x["ev_visual"] for x in items])
    out["ev_dist"] = torch.stack([x["ev_dist"] for x in items])
    return out
