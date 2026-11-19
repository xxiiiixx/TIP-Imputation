"""TIP 注意力、字段编码与重建头；来源/版本见 docs/TIP_differences.md（Apache-2.0）。"""

import torch
from torch import nn


def init_weights(m):
    """保留官方初始化：Linear/Embedding 正态 std=.02；LayerNorm 权重为 1。"""
    if isinstance(m, (nn.Linear, nn.Embedding)):
        nn.init.normal_(m.weight, std=0.02)
    if isinstance(m, nn.LayerNorm):
        nn.init.zeros_(m.bias)
        nn.init.ones_(m.weight)
    if isinstance(m, nn.Linear) and m.bias is not None:
        nn.init.zeros_(m.bias)


class Mlp(nn.Module):
    """Transformer 前馈层：[B,L,D] → [B,L,D]，中间维度 D×ratio。"""

    def __init__(self, dim, ratio=4, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * ratio)
        self.fc2 = nn.Linear(dim * ratio, dim)
        self.act, self.drop = nn.GELU(), nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class Attention(nn.Module):
    """多头自注意力；输入 [B,L,D]，可选加性 mask [B,1,L,L]，输出同形状。"""

    def __init__(self, dim, heads=8, drop=0.0):
        super().__init__()
        self.heads, self.scale = heads, (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj, self.proj_drop = nn.Linear(dim, dim), nn.Dropout(drop)

    def forward(self, x, mask=None):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = q @ k.transpose(-2, -1) * self.scale
        if mask is not None:
            a = a + mask
        x = (a.softmax(-1) @ v).transpose(1, 2).reshape(b, n, d)
        return self.proj_drop(self.proj(x))


class CrossAttention(nn.Module):
    """表格作 query [B,L,D]、图像作 key/value [B,S,D]，输出 [B,L,D]。"""

    def __init__(self, dim, heads=8):
        super().__init__()
        self.heads, self.scale = heads, (dim // heads) ** -0.5
        self.kv_proj = nn.Linear(dim, dim * 2, bias=False)
        self.q_proj, self.proj = nn.Linear(dim, dim), nn.Linear(dim, dim)

    def forward(self, q, k):
        b, n, d = k.shape
        nq = q.shape[1]
        k, v = self.kv_proj(k).reshape(b, n, 2, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q = self.q_proj(q).reshape(b, nq, self.heads, d // self.heads).permute(0, 2, 1, 3)
        a = (q @ k.transpose(-2, -1) * self.scale).softmax(-1)
        return self.proj((a @ v).transpose(1, 2).reshape(b, nq, d))


class Block(nn.Module):
    """官方 pre-norm 残差块：自注意力 → 可选跨模态注意力 → 前馈网络。"""

    def __init__(self, dim, heads=8, cross=False, drop=0.0, ratio=4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, drop)
        self.mlp = Mlp(dim, ratio, drop)
        self.cross = cross
        if cross:
            self.cross_norm = nn.LayerNorm(dim)
            self.cross_attn = CrossAttention(dim, heads)

    def forward(self, x, encoder_hidden_states=None, mask=None):
        x = x + self.attn(self.norm1(x), mask)
        if self.cross:
            x = x + self.cross_attn(self.cross_norm(x), encoder_hidden_states)
        return x + self.mlp(self.norm2(x))


class TabularTransformerEncoder(nn.Module):
    """混合类型表格编码器：[B,C+N] → [B,1+C+N,D]，第 0 个为 CLS。

    类别字段共享带 offset 的词表；数值字段共享 Linear(1,D)，列 embedding 区分字段。
    例：cards=[3,4] 时 offsets=[0,3]，第二列的类别 1 映射到全局 ID 4。"""

    def __init__(self, cfg, cards, num_con):
        super().__init__()
        d = cfg["dim"]
        self.num_cat, self.num_con = len(cards), num_con
        self.num_unique_cat = sum(cards)
        self.register_buffer(
            "cat_offsets", torch.tensor([0] + cards[:-1]).cumsum(0), persistent=False
        )
        self.register_buffer(
            "pos_ids", torch.arange(len(cards) + num_con + 1)[None], persistent=False
        )
        self.cat_embedding = nn.Embedding(sum(cards), d)
        self.con_proj = nn.Linear(1, d)
        self.cls_token = nn.Parameter(torch.empty(1, 1, d))
        self.mask_special_token = nn.Parameter(torch.empty(1, 1, d))
        self.column_embedding = nn.Embedding(len(cards) + num_con + 1, d)
        self.norm = nn.LayerNorm(d)
        self.dropout = nn.Dropout(cfg["embedding_dropout"])
        self.transformer_blocks = nn.ModuleList(
            [
                Block(d, cfg["heads"], drop=cfg["dropout"], ratio=cfg["mlp_ratio"])
                for _ in range(cfg["tab_layers"])
            ]
        )
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_special_token, std=0.02)
        self.apply(init_weights)

    def embedding(self, x, mask_special=None):
        # 先清理隐藏输入，再替换 MSK：隐藏 NaN/非法 ID 不进入 embedding。
        """字段值嵌入、MSK 替换、拼接 CLS 和列 embedding。

        隐藏值先置 0 再嵌入，避免 NaN/非法类别造成错误；随后整个 token 被 MSK 替换。"""
        if mask_special is not None:
            x = x.masked_fill(mask_special, 0)
        cat = self.cat_embedding(x[:, : self.num_cat].long() + self.cat_offsets)
        con = self.con_proj(x[:, self.num_cat :, None])
        x = torch.cat([cat, con], 1)
        if mask_special is not None:
            x = torch.where(mask_special[..., None], self.mask_special_token, x)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1)
        return self.dropout(self.norm(x + self.column_embedding(self.pos_ids)))

    def forward(self, x, mask=None, mask_special=None):
        """mask 控制注意力边，mask_special 控制 MSK 替换，均为 [B,C+N] bool。

        默认两者相同。被遮盖字段不能作为其他 query 的 key，但保留自己的对角连接。"""
        x = self.embedding(x, mask_special)
        attn_mask = None
        if mask is not None:
            m = torch.cat(
                [torch.zeros(len(mask), 1, dtype=torch.bool, device=mask.device), mask], 1
            )
            # 官方规则：屏蔽缺失 key 的非对角连接，但保留自身连接；不是普通 padding mask。
            offdiag = ~torch.eye(m.shape[1], dtype=torch.bool, device=m.device)
            attn_mask = (m[:, None, :] & offdiag).unsqueeze(1).float() * -1e9
        for block in self.transformer_blocks:
            x = block(x, mask=attn_mask)
        return x


class MultimodalTransformerEncoder(nn.Module):
    """融合表格 [B,L,D] 与 ResNet 网格 [B,2048,h,w]，输出 [B,L,D]。"""

    def __init__(self, cfg):
        super().__init__()
        d = cfg["dim"]
        self.image_proj, self.image_norm = nn.Linear(2048, d), nn.LayerNorm(d)
        self.tabular_proj = nn.Identity()
        # 官方融合块不使用表格编码器的 drop_rate。
        self.transformer_blocks = nn.ModuleList(
            [
                Block(d, cfg["heads"], cross=True, ratio=cfg["mlp_ratio"])
                for _ in range(cfg["fusion_layers"])
            ]
        )
        self.norm = nn.LayerNorm(d)
        self.apply(init_weights)

    def forward(self, x, image_features, extra=None):
        """网格展平为 h×w 个视觉 token；每层让表格 query 读取完整视觉空间信息。

        `extra [B,M,D]` 是额外证据 token（M6），接在视觉 token 之后一起作 key/value。"""
        image_features = image_features.flatten(2).transpose(1, 2)
        image_features = self.image_norm(self.image_proj(image_features))
        if extra is not None:
            image_features = torch.cat([image_features, extra], dim=1)
        for block in self.transformer_blocks:
            x = block(x, image_features)
        return self.norm(x)


class TabularPredictor(nn.Module):
    """去掉 CLS，输出类别 [B,C,sum(cards)] 和数值 [B,N,1]。

    保留官方全局类别 softmax；不可悄悄改成每个字段单独的类别分类头。"""

    def __init__(self, dim, cards, num_con):
        super().__init__()
        self.num_cat = len(cards)
        self.cat_classifier = nn.Linear(dim, sum(cards))
        self.con_regressor = nn.Linear(dim, 1)
        self.apply(init_weights)

    def forward(self, x):
        x = x[:, 1:]
        return self.cat_classifier(x[:, : self.num_cat]), self.con_regressor(x[:, self.num_cat :])
