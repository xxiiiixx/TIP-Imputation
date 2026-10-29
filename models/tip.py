"""TIP 预训练与推理：官方三损失（ITC/ITM/MTR），Lightning 管理训练。"""

import math
import torch
from torch import nn
import pytorch_lightning as pl
from torchvision.models import resnet50, ResNet50_Weights
from .blocks import TabularTransformerEncoder, MultimodalTransformerEncoder, TabularPredictor
from .losses import negative_indices


def projection(n, h, o):
    """投影头 [B,n] → [B,o]；与 lightly 1.2.22 一致：两层带 bias 的 Linear，无 BN。"""
    return nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, o))


class TIP(pl.LightningModule):
    """TIP 三损失预训练。

    cfg 来自 YAML，metadata 来自预处理；类别数从训练词典读取，不硬编码。
    B=批大小，C=类别字段数，K=类别总数，N=数值字段数，D=隐藏维度。"""

    def __init__(self, cfg, metadata):
        super().__init__()
        self.save_hyperparameters({"cfg": cfg, "metadata": metadata})
        self.cfg, self.meta = cfg, metadata
        m = cfg["model"]
        cards = metadata["cardinalities"]
        self.nc, self.nn = len(cards), len(metadata["numerical"])
        weights = {"none": None, "imagenet1k_v1": ResNet50_Weights.IMAGENET1K_V1}[
            m["resnet_weights"]
        ]
        # 官方默认随机初始化且全部可训练；不能擅自冻结或加载 ImageNet 权重。
        r = resnet50(weights=weights)
        self.encoder_imaging = nn.Sequential(*list(r.children())[:-2])
        self.projector_imaging = projection(2048, 2048, m["projection_dim"])
        self.encoder_tabular = TabularTransformerEncoder(m, cards, self.nn)
        self.projector_tabular = projection(m["dim"], m["dim"], m["projection_dim"])
        self.encoder_multimodal = MultimodalTransformerEncoder(m)
        self.predictor_tabular = TabularPredictor(m["dim"], cards, self.nn)
        self.itm_head = nn.Linear(m["dim"], 2)

    def image(self, x):
        """RGB [B,3,H,W] → 对比投影 [B,P]、空间网格 [B,2048,H/32,W/32]。"""
        f = self.encoder_imaging(x)
        return self.projector_imaging(f.mean((2, 3))), f

    def matching(self, f, t, logits, negatives=None):
        """ITM：空间图像 f、表格序列 t、ITC 相似度 logits [B,B] → 标量损失。

        B 个正对与 2B 个困难负对共同做二分类；negatives 可指定两组负索引。"""
        nt, ni = negative_indices(logits) if negatives is None else negatives
        pos = self.encoder_multimodal(t, f)[:, 0]
        neg = self.encoder_multimodal(torch.cat([t, t[nt]]), torch.cat([f[ni], f]))[:, 0]
        z = self.itm_head(torch.cat([pos, neg]))
        labels = torch.cat([torch.ones(len(f)), torch.zeros(2 * len(f))]).long().to(f.device)
        return nn.functional.cross_entropy(z, labels)

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self.step(batch, "val")

    def configure_optimizers(self):
        """warmup/cosine，超参由 YAML 的 optim 段提供。"""
        o = self.cfg["optim"]
        opt = torch.optim.Adam(
            (p for p in self.parameters() if p.requires_grad),
            lr=o["lr"],
            weight_decay=o["weight_decay"],
            betas=tuple(o["betas"]),
            eps=o["eps"],
        )
        warm, total = o["warmup_epochs"], self.cfg["trainer"]["max_epochs"]

        def schedule(e):
            if warm and e < warm:
                return e / max(warm - 1, 1)
            return 0.5 * (1 + math.cos(math.pi * (e - warm) / (total - warm)))

        # bolts 0.5.0 调度的闭式等价形式，按 epoch 更新。
        sch = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}
