"""bag 样本的 TIP：一条记录一个样本，多张图平均池化后再与表格做对比。

与 `models/tip.py` 的关系：编码器、优化器、MTR 全部继承，只改两处
  1. 图像侧：n 张图 → 逐图编码 → 按 mask 平均池化成一个 bag 表示；
  2. ITC：bag 级 InfoNCE 为主项（对角天然正确，同记录不再互相为负），
     图像级多正样本 InfoNCE 为辅助项（每张图与自己的表格行配对）。
ITM 用池化后的空间网格，MTR 仍只监督人工遮盖的表格单元。
"""

import torch
from torch import nn

from .losses import contrastive, multi_positive, reconstruction
from .tip import TIP


def _segment_softmax(scores, owner, b):
    """按 owner 分组做 softmax；空组（不该出现）结果为 0，不会出 NaN。"""
    mx = torch.zeros(b, device=scores.device, dtype=scores.dtype).scatter_reduce_(
        0, owner, scores, "amax", include_self=False
    )
    w = (scores - mx[owner]).exp()
    denom = torch.zeros(b, device=scores.device, dtype=scores.dtype).index_add_(0, owner, w)
    return w / denom[owner].clamp_min(1e-12)


class TIPBag(TIP):
    """一条记录一个样本的 TIP；batch 里每个元素是一条记录。"""

    def __init__(self, cfg, metadata):
        super().__init__(cfg, metadata)
        # aggregate: mean（基线）或 attention（M1：按图打权重，不再等权平均）
        self.aggregate = cfg["model"].get("aggregate", "mean")
        if self.aggregate == "attention":
            p = cfg["model"]["projection_dim"]
            self.bag_attention = nn.Sequential(
                nn.Linear(p, max(p // 2, 1)), nn.Tanh(), nn.Linear(max(p // 2, 1), 1)
            )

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

        比 `TIP.forward` 多一个 `mask`：`images [B,n,3,H,W]`，`mask [B,n]` 标记哪几格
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
        # 每 20 步落一个点：epoch 级日志一条曲线只有一个点，看不出趋势。
        if split == "train" and self.global_step % 20 == 0:
            self.log("train/step_loss", loss, on_step=True, on_epoch=False,
                     batch_size=len(batch["images"]))
        return loss
