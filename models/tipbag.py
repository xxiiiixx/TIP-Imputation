"""TIPBag：一条记录（1..k_max 张图 + 一行表格）的三损失对比预训练。

    ITC  袋向量 ↔ 表格向量做 InfoNCE，袋级为主、图像级为辅助项
    ITM  逐个 (袋, 表格) 判是否配对，困难负样本由相似度采
    MTR  遮住表格的单元，用图 + 剩余字段重建

评测走 `predict_bag`：整袋进模型，不再逐图。
"""

import math
import torch
from torch import nn
import pytorch_lightning as pl
from torchvision.models import resnet50, ResNet50_Weights
from .blocks import TabularTransformerEncoder, MultimodalTransformerEncoder, TabularPredictor
from .losses import contrastive, multi_positive, negative_indices, reconstruction


def projection(n, h, o):
    """投影头 [B,n] → [B,o]；与 lightly 1.2.22 一致：两层带 bias 的 Linear，无 BN。"""
    return nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Linear(h, o))


def _segment_softmax(scores, owner, b):
    """按 owner 分组做 softmax；空组（不该出现）结果为 0，不会出 NaN。"""
    mx = torch.zeros(b, device=scores.device, dtype=scores.dtype).scatter_reduce_(
        0, owner, scores, "amax", include_self=False
    )
    w = (scores - mx[owner]).exp()
    denom = torch.zeros(b, device=scores.device, dtype=scores.dtype).index_add_(0, owner, w)
    return w / denom[owner].clamp_min(1e-12)


class TIPBag(pl.LightningModule):
    """三损失预训练主体。

    cfg 来自 YAML，metadata 来自预处理；类别数从训练词典读，不硬编码。
    记 B=记录数、n=袋内最大图数、C=类别字段数、N=数值字段数、P=嵌入维度。"""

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

        # aggregate: mean（基线）或 attention（M1：按图打权重，不再等权平均）
        self.aggregate = cfg["model"].get("aggregate", "mean")
        if self.aggregate == "attention":
            p = cfg["model"]["projection_dim"]
            self.bag_attention = nn.Sequential(
                nn.Linear(p, max(p // 2, 1)), nn.Tanh(), nn.Linear(max(p // 2, 1), 1)
            )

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

    def bag(self, images, mask):
        """images [B,n,3,H,W]、mask [B,n] → (bag 特征 [B,P], bag 网格 [B,2048,h,w],
        逐图特征 [M,P], 每张图所属记录 [M])。空位不参与编码，也不参与平均。"""
        b, n = mask.shape
        flat = mask.reshape(-1)
        counts = mask.sum(1)
        z, f = self.image(images.reshape(b * n, *images.shape[2:])[flat])
        owner = torch.arange(b, device=mask.device).repeat_interleave(counts)
        if self.aggregate == "attention":
            w = _segment_softmax(self.bag_attention(z).squeeze(-1), owner, b)
            zbag = z.new_zeros(b, z.shape[1]).index_add_(0, owner, z * w[:, None])
            fbag = f.new_zeros(b, *f.shape[1:]).index_add_(0, owner, f * w[:, None, None, None])
            return zbag, fbag, z, owner
        zbag = z.new_zeros(b, z.shape[1]).index_add_(0, owner, z)
        fbag = f.new_zeros(b, *f.shape[1:]).index_add_(0, owner, f)
        count = counts.clamp_min(1).to(z.dtype)
        return zbag / count[:, None], fbag / count[:, None, None, None], z, owner

    def predict_bag(self, images, mask, values, missing):
        """评测前向：一条记录一次，n 张图池化后再重建。

        比 `TIPBag.forward` 多一个 `mask`：`images [B,n,3,H,W]`，`mask [B,n]` 标记哪几格
        是真实图像。评测必须走这条路径，否则多图只在训练期存在、评测只剩一张图。"""
        _, f, _, _ = self.bag(images, mask)
        t = self.encoder_tabular(values, missing, missing)
        return self.predictor_tabular(self.encoder_multimodal(t, f))

    def pretrain_loss(self, b, validation=False):
        """ITC(bag + 图像辅助)/ITM/MTR；返回 (loss, 各项字典)。

        itc_bag 的对角线就是正样本：一条记录一行，不存在同记录多行竞争。
        itc_img 让每张图仍对自己的表格行负责，保住 TIP 的图像级检索能力。"""
        zi, f, z_all, owner = self.bag(b["images"], b["bag"])
        x = b["target"] if validation else b["corrupt"]
        t = self.encoder_tabular(x, b["natural"], b["natural"])
        zt = self.projector_tabular(t[:, 0])
        temperature, alpha = self.cfg["loss"]["temperature"], self.cfg["loss"]["itc_alpha"]
        itc_bag, logits = contrastive(zi, zt, temperature, alpha)
        itc_img, _ = multi_positive(z_all, zt, owner, temperature, alpha)
        beta = self.cfg["loss"].get("image_aux_weight", 0.0)
        itc = itc_bag + beta * itc_img
        itm = self.matching(f, t, logits)
        tmask = self.encoder_tabular(b["input"], b["missing"], b["missing"])
        pred = self.predictor_tabular(self.encoder_multimodal(tmask, f))
        mtr = reconstruction(pred, b["target"], b["mask"], self.encoder_tabular.cat_offsets)
        w = self.cfg["loss"]["weights"]
        terms = {"itc": itc, "itc_bag": itc_bag, "itc_img": itc_img, "itm": itm, "mtr": mtr}
        return (itc * w[0] + itm * w[1] + mtr * w[2]) / sum(w), terms

    def step(self, batch, split):
        """按记录数（不是图像数）汇总 epoch 指标。"""
        loss, terms = self.pretrain_loss(batch, validation=split == "val")
        self.log_dict(
            {f"{split}/{k}": v for k, v in {"loss": loss, **terms}.items()},
            on_step=False,
            on_epoch=True,
            batch_size=len(batch["images"]),
        )
        return loss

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
