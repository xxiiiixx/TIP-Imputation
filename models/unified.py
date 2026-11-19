"""M7.2：统一序列融合 —— 自身图、自身表、邻居图、邻居表放进同一条序列。

序列布局（每段末尾一个可学习的 SEP，段嵌入区分来源）：

    [自身图 ×16] [SEP] [CLS + 自身表 ×17] [SEP]  ( [邻居图 ×1 | 邻居表 ×17 | SEP] × k )

- 邻居的字段 token 与自身字段**共享列嵌入**，注意力因此能按「同一列」对齐。
- 每个邻居块末尾的 SEP 带上该邻居的分数特征（距离、排名、有效邻居数）。
- 自身表块末尾的 SEP 带上可见字段数。
- 输出是数值残差：pred = 冻结的 TIP 输出 + Δ(自身字段状态)。类别完全交给 TIP。
"""

import torch
from torch import nn

from .blocks import Block
from .tipbag import TIPBag


class TIPUnified(TIPBag):
    def __init__(self, cfg, metadata):
        super().__init__(cfg, metadata)
        d = cfg["model"]["dim"]
        self.fusion_blocks = nn.ModuleList(
            [Block(d, cfg["model"]["heads"], cross=False, ratio=cfg["model"]["mlp_ratio"])
             for _ in range(cfg["model"]["fusion_layers"])]
        )
        self.seg_self_image = nn.Parameter(torch.zeros(d))
        self.seg_sep_self = nn.Parameter(torch.zeros(d))
        self.seg_own_table = nn.Parameter(torch.zeros(d))
        self.seg_sep_own = nn.Parameter(torch.zeros(d))
        self.seg_nbr_image = nn.Parameter(torch.zeros(d))
        self.seg_nbr_table = nn.Parameter(torch.zeros(d))
        self.seg_sep_nbr = nn.Parameter(torch.zeros(d))
        self.score_proj = nn.Linear(3, d)
        self.nvis_proj = nn.Linear(1, d)
        self.correction = nn.Linear(d, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def _image_proj(self, x):
        return self.encoder_multimodal.image_norm(self.encoder_multimodal.image_proj(x))

    def _neighbor_blocks(self, visual, values, dist):
        b, k, _ = visual.shape
        img = self._image_proj(visual) + self.seg_nbr_image          # [B,k,d]
        tab = self.encoder_tabular.embedding(values.reshape(b * k, -1), None)
        tab = tab[:, 1:].reshape(b, k, -1, tab.shape[-1]) + self.seg_nbr_table
        rank = torch.linspace(0, 1, k, device=dist.device)[None, :, None].expand(b, k, 1)
        eff = 1.0 / (dist.exp()[:, :, None] + 1.0)
        feat = torch.cat([dist.unsqueeze(-1), rank, eff], dim=-1)     # [B,k,3]
        sep = (self.seg_sep_nbr + self.score_proj(feat)).unsqueeze(2)  # [B,k,1,d]
        return torch.cat([img.unsqueeze(2), tab, sep], dim=2).reshape(b, k * (tab.shape[2] + 2), -1)

    def predict_unified(self, images, bag, values, missing, visual, ev_values, ev_distance):
        _, f, _, _ = self.bag(images, bag)
        t = self.encoder_tabular(values, missing, missing)
        cat, base = self.predictor_tabular(self.encoder_multimodal(t, f))

        b, k, _ = visual.shape
        img_self = self._image_proj(f.flatten(2).transpose(1, 2)) + self.seg_self_image
        sep_self = self.seg_sep_self + self.nvis_proj(
            (~missing).sum(1, keepdim=True).float().unsqueeze(-1)
        )                                                       # [B,1,D]
        own = t + self.seg_own_table
        sep_own = self.seg_sep_own.expand(b, 1, -1)

        seq = torch.cat([img_self, sep_self, own, sep_own,
                         self._neighbor_blocks(visual, ev_values, ev_distance)], dim=1)
        for blk in self.fusion_blocks:
            seq = blk(seq)
        fields = seq[:, img_self.shape[1] + 2 : img_self.shape[1] + 2 + 17]
        delta = self.correction(fields)[:, self.nc :]
        return cat, base + delta
