"""DVM 的 TIP 主体：保留官方模型和三损失，使用 Lightning 管理训练。"""

import math
import torch
from torch import nn
import pytorch_lightning as pl
from torchvision.models import resnet50, ResNet50_Weights
from .blocks import TabularTransformerEncoder, MultimodalTransformerEncoder, TabularPredictor
from .losses import contrastive, reconstruction, negative_indices


def projection(n, h, o):
    """投影头 [B,n] → [B,o]；与 lightly 1.2.22 一致：两层带 bias 的 Linear，无 BN。"""
    return nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, o))


class TIP(pl.LightningModule):
    """TIP 三损失预训练与独立的 MTR 填补适配。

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

        # 只在填补适配中冻结；沿用预训练重建头，不随机重置它。
        if cfg.get("freeze_backbone", False):
            if cfg["stage"] != "impute" or cfg["method"] != "tip":
                raise ValueError("freeze_backbone only supports TIP imputation adaptation.")
            self.requires_grad_(False)
            self.predictor_tabular.requires_grad_(True)
            self.train(self.training)

    def train(self, mode=True):
        """冻结组仅重建头进入训练模式；Lightning 切换模式后主干 BN/Dropout 仍固定。"""
        super().train(mode)
        if self.cfg.get("freeze_backbone", False):
            for name, module in self.named_children():
                if name != "predictor_tabular":
                    module.eval()
        return self

    def image(self, x):
        """RGB [B,3,H,W] → 对比投影 [B,P]、空间网格 [B,2048,H/32,W/32]。"""
        f = self.encoder_imaging(x)
        return self.projector_imaging(f.mean((2, 3))), f

    def forward(self, image, values, missing):
        """填补前向：image [B,3,H,W]、values/missing [B,C+N]。

        missing=True 表示不可见；输出类别 logits [B,C,K]、数值 [B,N,1]。
        例：missing[:,0]=True 时，第一类别字段的输入值不会进入编码器。"""
        _, f = self.image(image)
        t = self.encoder_tabular(values, missing, missing)
        return self.predictor_tabular(self.encoder_multimodal(t, f))

    def matching(self, f, t, logits, negatives=None):
        """ITM：空间图像 f、表格序列 t、ITC 相似度 logits [B,B] → 标量损失。

        B 个正对与 2B 个困难负对共同做二分类；negatives 可指定两组负索引。"""
        nt, ni = negative_indices(logits) if negatives is None else negatives
        pos = self.encoder_multimodal(t, f)[:, 0]
        neg = self.encoder_multimodal(torch.cat([t, t[nt]]), torch.cat([f[ni], f]))[:, 0]
        z = self.itm_head(torch.cat([pos, neg]))
        labels = torch.cat([torch.ones(len(f)), torch.zeros(2 * len(f))]).long().to(f.device)
        return nn.functional.cross_entropy(z, labels)

    def pretrain_loss(self, b, validation=False):
        """计算官方 ITC/ITM/MTR，默认总损失为三项算术平均。

        b 为 DataModule 的字典批次；验证时 ITC 使用原始表格与未增强图像。
        MTR 仅在人工遮盖且有真值的 b['mask'] 位置监督。返回 (loss, 各项字典)。"""
        zi, f = self.image(b["image"])
        x = b["target"] if validation else b["corrupt"]
        t = self.encoder_tabular(x, b["natural"], b["natural"])
        zt = self.projector_tabular(t[:, 0])
        itc, logits = contrastive(
            zi, zt, self.cfg["loss"]["temperature"], self.cfg["loss"]["itc_alpha"]
        )
        itm = self.matching(f, t, logits)
        tmask = self.encoder_tabular(b["input"], b["missing"], b["missing"])
        pred = self.predictor_tabular(self.encoder_multimodal(tmask, f))
        mtr = reconstruction(pred, b["target"], b["mask"], self.encoder_tabular.cat_offsets)
        w = self.cfg["loss"]["weights"]
        return (itc * w[0] + itm * w[1] + mtr * w[2]) / sum(w), {"itc": itc, "itm": itm, "mtr": mtr}

    def impute_loss(self, b):
        """独立适配阶段只优化 MTR；这不是对官方三损失预训练的替换。"""
        pred = self(b["image"], b["input"], b["missing"])
        loss = reconstruction(pred, b["target"], b["mask"], self.encoder_tabular.cat_offsets)
        return loss, {"mtr": loss}

    def step(self, batch, split):
        """计算一个训练/验证 batch 的损失，并按真实 batch 大小汇总 epoch 指标。"""
        if self.cfg["stage"] == "pretrain":
            loss, terms = self.pretrain_loss(batch, validation=split == "val")
        else:
            loss, terms = self.impute_loss(batch)
        self.log_dict(
            {f"{split}/{k}": v for k, v in {"loss": loss, **terms}.items()},
            on_step=False,
            on_epoch=True,
            batch_size=len(batch["image"]),
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self.step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self.step(batch, "val")

    def configure_optimizers(self):
        """预训练沿用 warmup/cosine；适配默认 Adam 固定学习率，超参由独立配置提供。"""
        o = self.cfg["optim"]
        opt = torch.optim.Adam(
            (p for p in self.parameters() if p.requires_grad),
            lr=o["lr"],
            weight_decay=o["weight_decay"],
            betas=tuple(o["betas"]),
            eps=o["eps"],
        )
        if o.get("scheduler", "warmup_cosine") == "none":
            return opt
        warm, total = o["warmup_epochs"], self.cfg["trainer"]["max_epochs"]

        def schedule(e):
            if warm and e < warm:
                return e / max(warm - 1, 1)
            return 0.5 * (1 + math.cos(math.pi * (e - warm) / (total - warm)))

        # bolts 0.5.0 调度的闭式等价形式，按 epoch 更新。
        sch = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}


class TabularOnly(TIP):
    """去图像适配消融：复用 TIP 表格编码器/重建头，forward 不读取图像。"""

    def forward(self, image, values, missing):
        return self.predictor_tabular(self.encoder_tabular(values, missing, missing))

