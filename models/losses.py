"""TIP 三项损失的计算；保留官方归约方式及 log 中的 1e-8。"""

import torch
from torch.nn import functional as F


def contrastive(image, table, temperature=0.1, alpha=0.5):
    """ITC：image/table [B,P] → 双向 InfoNCE 标量与相似度 [B,B]；对角为正样本。"""
    logits = F.normalize(image, dim=1) @ F.normalize(table, dim=1).T / temperature
    labels = torch.arange(len(image), device=image.device)
    return alpha * F.cross_entropy(logits, labels) + (1 - alpha) * F.cross_entropy(
        logits.T, labels
    ), logits


def multi_positive(image, table, labels, temperature=0.1, alpha=0.5):
    """ITC 的多正样本形式：image [M,P]、table [B,P]、labels [M] 指向各自的表格行。

    图像侧每个锚点只有 1 个正样本（它自己的表格行），表格侧每个锚点有 n_b 个
    正样本（同一条记录的所有图），按 SupCon 的写法对正样本取平均。
    因此同记录的多张图不再互相当负样本。"""
    logits = F.normalize(image, dim=1) @ F.normalize(table, dim=1).T / temperature
    image_to_table = F.cross_entropy(logits, labels)
    log_prob = logits.T.log_softmax(1)
    mask = (labels[None, :] == torch.arange(len(table), device=logits.device)[:, None]).float()
    table_to_image = -(log_prob * mask).sum(1) / mask.sum(1).clamp_min(1)
    return alpha * image_to_table + (1 - alpha) * table_to_image.mean(), logits


def cell_errors(out, target, offsets):
    """输出每单元损失 [B,C+N]，尚不归约、不应用 mask。

    out=(类别 logits [B,C,K], 数值 [B,N,1])，target 为安全占位后的 [B,C+N]。
    类别按全局 offsets 取 -log(softmax+1e-8)，数值为平方误差，保留官方公式。"""
    nc = len(offsets)
    ids = target[:, :nc].long() + offsets
    cat = -(out[0].softmax(-1) + 1e-8).log().gather(-1, ids[..., None]).squeeze(-1)
    num = (out[1].squeeze(-1) - target[:, nc:]).square()
    return torch.cat([cat, num], 1)


def mixed_mean(errors, mask, nc):
    # 空类别/数值掩码项取 0，避免 0/0；非空时与官方公式相同。
    """分别平均被 mask 选中的类别/数值损失，再除以 2，返回标量。

    不是对全部字段统一平均；空类型项定义为 0，避免官方边界上的 0/0。"""
    cat = (errors[:, :nc] * mask[:, :nc]).sum() / mask[:, :nc].sum().clamp_min(1)
    num = (errors[:, nc:] * mask[:, nc:]).sum() / mask[:, nc:].sum().clamp_min(1)
    return (cat + num) / 2


def reconstruction(out, target, mask, offsets):
    """MTR；mask=True 仅表示有真值的人工遮盖位置，自然缺失不参与监督。"""
    return mixed_mean(cell_errors(out, target, offsets), mask, len(offsets))


def negative_indices(logits):
    """从 [B,B] ITC logits 按行采样负表格/负图像索引 [B]；对角概率置零。"""
    b = len(logits)
    if b < 2:
        raise ValueError("ITM requires at least 2 examples per batch.")
    with torch.no_grad():
        wt = (logits.softmax(1) + 1e-4).fill_diagonal_(0)
        wi = (logits.T.softmax(1) + 1e-4).fill_diagonal_(0)
        # 向量化采样与官方逐行采样的分布相同，但随机数消费顺序不同。
        return torch.multinomial(wt, 1).squeeze(1), torch.multinomial(wi, 1).squeeze(1)
