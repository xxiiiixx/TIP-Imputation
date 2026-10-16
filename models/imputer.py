"""上一轮的字段效用门控候选方法；与 TIP 预训练主体分离。"""

import torch
from torch import nn
from .tip import TIP
from .blocks import TabularPredictor
from .losses import cell_errors, mixed_mean, reconstruction


class UtilityGatedTIP(TIP):
    """保留上一轮的字段效用门控候选原型；未证明优于 TIP，也不宣称新颖性成立。"""

    def __init__(self, cfg, metadata):
        super().__init__(cfg, metadata)
        d = cfg["model"]["dim"]
        self.tab_head = TabularPredictor(d, metadata["cardinalities"], self.nn)
        self.gate = nn.Sequential(
            nn.Linear(3 * d + 1, cfg["gate"]["hidden"]),
            nn.GELU(),
            nn.Linear(cfg["gate"]["hidden"], 1),
        )

        # 新组固定整个 TIP（含原多模态重建头），只训练表格专家和门控。
        # 开关只属于 FUG；不改变父类 TIP 的冻结策略或已有 FUG 默认行为。
        if cfg["gate"].get("freeze_pretrained", False):
            self.requires_grad_(False)
            self.tab_head.requires_grad_(True)
            self.gate.requires_grad_(True)
            self.train(self.training)

    def train(self, mode=True):
        """新冻结组保持 TIP 参数及 BN/Dropout 状态固定，两个新增模块跟随训练模式。"""
        super().train(mode)
        if self.cfg["gate"].get("freeze_pretrained", False):
            for name, module in self.named_children():
                if name not in ("tab_head", "gate"):
                    module.eval()
        return self

    def experts(self, image, values, missing):
        """图像和隐藏后的表格 → 两专家输出与门控 logits [B,C+N]。

        门控只读取表格 t、融合 u、u-t 和缺失比例；不读取被隐藏的真值。"""
        _, f = self.image(image)
        t = self.encoder_tabular(values, missing, missing)
        u = self.encoder_multimodal(t, f)
        frac = missing.float().mean(1)[:, None, None].expand(-1, self.nc + self.nn, 1)
        # 门控输入仅来自隐藏后的表示与缺失比例，不含真值。
        g = self.gate(torch.cat([t[:, 1:], u[:, 1:], u[:, 1:] - t[:, 1:], frac], -1)).squeeze(-1)
        return self.tab_head(t), self.predictor_tabular(u), g

    def combine(self, a, b, g):
        """按字段 sigmoid(g) 混合类别概率和数值点估计；fixed_weight 用于固定门消融。"""
        weight = g.sigmoid()
        fixed = self.cfg["gate"]["fixed_weight"]
        if fixed is not None:
            weight = torch.full_like(weight, fixed)
        w = weight[:, : self.nc, None]
        # 在概率空间混合，随后取 log；保留官方全局类别空间。
        cat = ((1 - w) * a[0].softmax(-1) + w * b[0].softmax(-1)).clamp_min(1e-30).log()
        w = weight[:, self.nc :, None]
        return cat, (1 - w) * a[1] + w * b[1]

    def forward(self, image, values, missing):
        """与 TIP.forward 接口一致；返回融合后的类别 log 概率和数值预测。"""
        a, b, g = self.experts(image, values, missing)
        return self.combine(a, b, g)

    def impute_loss(self, batch):
        """适配损失 = 混合重建 + 专家辅助项 + 效用监督项。

        效用软标签 sigmoid((表格误差-多模态误差)/T) 停止梯度；真值只作训练监督。
        训练时按配置循环错配图像，不额外调用 ResNet；此操作不构成因果保证。"""
        image = batch["image"]
        # 错配是既有训练对照操作，不意味着因果识别。
        # 循环位移保证 batch>=2 时不与自身配对，无额外 ResNet 前向。
        if self.training:
            use_wrong = (
                torch.rand(len(image), device=image.device)
                < self.cfg["gate"]["shuffle_probability"]
            )
            image = torch.where(use_wrong[:, None, None, None], image.roll(1, 0), image)
        a, b, g = self.experts(image, batch["input"], batch["missing"])
        offsets = self.encoder_tabular.cat_offsets
        ea, eb = cell_errors(a, batch["target"], offsets), cell_errors(b, batch["target"], offsets)
        # 真值只用于监督门控，detach 阻止目标随当前反传一起优化。
        utility = ((ea - eb).detach() / self.cfg["gate"]["temperature"]).sigmoid()
        gate_loss = mixed_mean(
            nn.functional.binary_cross_entropy_with_logits(g, utility, reduction="none"),
            batch["mask"],
            self.nc,
        )
        expert = (
            mixed_mean(ea, batch["mask"], self.nc) + mixed_mean(eb, batch["mask"], self.nc)
        ) / 2
        rec = reconstruction(self.combine(a, b, g), batch["target"], batch["mask"], offsets)
        loss = (
            rec
            + self.cfg["gate"]["expert_weight"] * expert
            + self.cfg["gate"]["utility_weight"] * gate_loss
        )
        return loss, {"mtr": rec, "expert": expert, "gate": gate_loss}

