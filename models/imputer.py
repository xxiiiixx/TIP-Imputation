"""冻结 TIP，在预测差异方向上联合训练表格专家和字段门控。"""

import torch
from torch import nn
from .tip import TIP
from .blocks import TabularPredictor
from .losses import reconstruction


def make_gate(input_dim, hidden_dims):
    """字段输入 [B,F,input_dim] → 无界系数 [B,F,1]；末层零初始化。"""
    h1, h2 = hidden_dims
    gate = nn.Sequential(
        nn.Linear(input_dim, h1), nn.GELU(),
        nn.Linear(h1, h2), nn.GELU(), nn.Linear(h2, 1),
    )
    nn.init.zeros_(gate[-1].weight)
    nn.init.zeros_(gate[-1].bias)
    return gate


class FrozenGatedTIP(TIP):
    """固定整个 TIP，只训练 tab_head、cat_gate 和 num_gate。

    C=类别字段数，N=数值字段数，K=类别总数，D=表征维度。
    beta 是外推系数而非概率；beta=0 时输出严格退化为 TIP。
    """

    def __init__(self, cfg, metadata):
        super().__init__(cfg, metadata)
        self.requires_grad_(False)
        d = cfg["model"]["dim"]
        cards = metadata["cardinalities"]
        self.tab_head = TabularPredictor(d, cards, self.nn)
        self.tab_head.load_state_dict(self.predictor_tabular.state_dict())
        hidden = cfg["gate"]["hidden_dims"]
        self.cat_gate = make_gate(3 * d + 1 + 2 * sum(cards), hidden)
        self.num_gate = make_gate(3 * d + 4, hidden)
        # 默认单阶段行为：表格头与门控同时可训练（与既有 checkpoint 兼容）。
        self.stage_name = "gate"
        self.train(self.training)

    def set_stage(self, name):
        """切换两阶段训练的状态。

        "tabular"：只训练表格头，门控参数冻结在零初始化处，因此 beta 恒为 0，
        融合预测严格等于 TIP；监控量应为 val/tabular。
        "gate"：表格头与门控共同训练，监控量应为 val/mtr。

        冻结门控而不是删除它，是为了让阶段二的 beta 从 0 起步，避免阶段一
        用一个尚未收敛的专家污染融合。
        """
        if name not in ("tabular", "gate"):
            raise ValueError(f"Unknown stage: {name}")
        self.stage_name = name
        for module in (self.cat_gate, self.num_gate):
            for p in module.parameters():
                p.requires_grad = name == "gate"
        return self

    def train(self, mode=True):
        """训练新增模块时，原 TIP 仍为 eval，固定 BN 统计及 Dropout 行为。"""
        super().train(mode)
        for name, module in self.named_children():
            if name not in ("tab_head", "cat_gate", "num_gate"):
                module.eval()
        return self

    def experts(self, image, values, missing):
        """隐藏后的输入 → 表格预测 a、TIP 预测 b、系数 beta [B,C+N]。

        门控输入包括字段表征、缺失比例及 detach 后的专家预测；不读取真值。
        表格预测 a 本身保留梯度，接受融合损失和自身重建损失的共同监督。
        """
        with torch.no_grad():
            _, f = self.image(image)
            t = self.encoder_tabular(values, missing, missing)
            u = self.encoder_multimodal(t, f)
            b = self.predictor_tabular(u)
        a = self.tab_head(t)
        frac = missing.float().mean(1)[:, None, None].expand(-1, self.nc + self.nn, 1)
        context = torch.cat([t[:, 1:], u[:, 1:], u[:, 1:] - t[:, 1:], frac], -1)
        cat_input = torch.cat([
            context[:, :self.nc], a[0].detach().softmax(-1), b[0].softmax(-1),
        ], -1)
        at, bm = a[1].detach(), b[1]
        num_input = torch.cat([context[:, self.nc:], at, bm, at - bm], -1)
        z = torch.cat([self.cat_gate(cat_input), self.num_gate(num_input)], 1).squeeze(-1)
        beta = self.cfg["gate"]["beta_max"] * z.tanh()
        return a, b, beta

    def combine(self, a, b, beta):
        """数值与类别 logits 均按 b + beta*(a-b) 融合，保持全局类别空间。"""
        cat = b[0] + beta[:, :self.nc, None] * (a[0] - b[0])
        num = b[1] + beta[:, self.nc:, None] * (a[1] - b[1])
        return cat, num

    def forward(self, image, values, missing):
        """返回类别 logits [B,C,K] 和标准化数值 [B,N,1]。"""
        return self.combine(*self.experts(image, values, missing))

    def impute_loss(self, batch):
        """融合 MTR + lambda_T*表格 MTR；只监督有真值的人工遮盖单元。

        不再使用专家误差差值的 sigmoid/BCE 软标签。beta=0 的初始阶段，
        表格辅助项仍提供梯度；分类和数值沿用 TIP 的分类型归约及损失公式。

        阶段一（tabular）门控被冻结，beta 恒为 0，rec 即 TIP 自身的损失，
        只有表格辅助项产生梯度；此时 val/mtr 是常数，选模必须改用 val/tabular。
        """
        a, b, beta = self.experts(batch["image"], batch["input"], batch["missing"])
        args = batch["target"], batch["mask"], self.encoder_tabular.cat_offsets
        rec = reconstruction(self.combine(a, b, beta), *args)
        tab = reconstruction(a, *args)
        return rec + self.cfg["gate"]["tabular_weight"] * tab, {"mtr": rec, "tabular": tab}


