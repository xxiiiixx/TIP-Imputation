"""M6 证据 token：把检索到的邻居送进融合层。

与后处理检索（retrieve_impute.py）的区别：邻居不是用来加权输出的，而是编码成
token 接在视觉 token 之后，让表格 query 在 cross-attention 里直接读。

一条邻居 → 2 个 token：
    图像  ResNet 池化特征（2048）经线性映射
    表格  17 个字段值 + 1 个邻居距离，经线性映射
两类各有一个可学习的类型嵌入，避免模型只靠数值区分来源。
"""

import torch
from torch import nn

from .tipbag import TIPBag


class EvidenceAdapter(nn.Module):
    """[B,k,2048] / [B,k,17] / [B,k] → [B, 2k, D] 证据 token。

    `drop [B,k]` 为 True 的位置整条邻居（图和表两个 token）置零，训练时随机丢弃，
    迫使模型不能只依赖某一个邻居。"""

    def __init__(self, dim, visual_dim=2048, fields=17):
        super().__init__()
        self.image = nn.Linear(visual_dim, dim)
        self.table = nn.Linear(fields + 1, dim)
        self.type_image = nn.Parameter(torch.zeros(dim))
        self.type_table = nn.Parameter(torch.zeros(dim))

    def forward(self, visual, values, distance, drop=None):
        image = self.image(visual) + self.type_image
        table = self.table(torch.cat([values, distance[..., None]], -1)) + self.type_table
        if drop is not None:
            image = image * drop[..., None]
            table = table * drop[..., None]
        return torch.cat([image, table], 1)


def keep_neighbors(rate, b, k, device):
    """每条样本随机保留邻居；至少留一个，避免整条证据被丢空。"""
    keep = torch.rand(b, k, device=device) >= rate
    keep[~keep.any(1), 0] = True
    return keep


class TIPEvidence(TIPBag):
    """TIPBag + 证据适配层；主干权重从 TIP checkpoint 初始化。"""

    def __init__(self, cfg, metadata):
        super().__init__(cfg, metadata)
        self.evidence = EvidenceAdapter(cfg["model"]["dim"])
        self.evidence_dropout = 0.0

    def _drop(self, visual):
        if not self.training or self.evidence_dropout <= 0:
            return None
        return keep_neighbors(self.evidence_dropout, visual.shape[0], visual.shape[1], visual.device)

    def predict_evidence(self, images, bag, values, missing, visual, ev_values, ev_distance):
        """评测与训练共用的前向：自己的图 + 自己的表 + 邻居证据。"""
        _, f, _, _ = self.bag(images, bag)
        t = self.encoder_tabular(values, missing, missing)
        extra = self.evidence(visual, ev_values, ev_distance, self._drop(visual))
        return self.predictor_tabular(self.encoder_multimodal(t, f, extra))


class TIPEvidenceResidual(TIPBag):
    """残差式证据：TIP 的输出原样保留，证据只产生数值修正量。

    pred_num = TIP_num + correction(u_with_evidence)
    类别完全交给 TIP；`correction` 零初始化，所以训练起点严格等于 TIP。"""

    def __init__(self, cfg, metadata):
        super().__init__(cfg, metadata)
        dim = cfg["model"]["dim"]
        self.evidence = EvidenceAdapter(dim)
        self.correction = nn.Linear(dim, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self.evidence_dropout = 0.0

    def _drop(self, visual):
        if not self.training or self.evidence_dropout <= 0:
            return None
        return keep_neighbors(self.evidence_dropout, visual.shape[0], visual.shape[1], visual.device)

    def predict_evidence(self, images, bag, values, missing, visual, ev_values, ev_distance):
        _, f, _, _ = self.bag(images, bag)
        t = self.encoder_tabular(values, missing, missing)
        cat, base = self.predictor_tabular(self.encoder_multimodal(t, f))
        extra = self.evidence(visual, ev_values, ev_distance, self._drop(visual))
        fused = self.encoder_multimodal(t, f, extra)
        delta = self.correction(fused[:, 1 + self.nc:])
        return cat, base + delta
