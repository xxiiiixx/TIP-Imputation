"""跨数值字段的两种汇总口径。

论文只报一个 RMSE，官方训练脚本的重建损失是
`((out-target)**2 * mask).sum() / mask.sum()`（`utils/reconstruct_loss.py`），
即按被遮单元池化；我们的主表一直用逐字段平均。两个口径在有字段缺测时
不相等，必须分开报，才能判断"比论文好"是口径差还是真差。

本模块只依赖标准库与 numpy，便于离线测试。
"""

import math


def continuous_aggregates(field_rmse, field_n):
    """field_rmse / field_n：同一批数值字段的标准化 RMSE 与单元数，按字段名对齐。

    返回 macro（逐字段平均，现有主表口径）与 micro（按单元池化，官方损失口径）。
    没有单元时返回 None 值。
    """
    names = [k for k in field_rmse if field_n.get(k, 0) > 0]
    if not names:
        return {"macro": None, "micro": None, "n": 0, "fields": 0}
    macro = sum(field_rmse[k] for k in names) / len(names)
    total = sum(field_n[k] for k in names)
    squared = sum(field_n[k] * field_rmse[k] ** 2 for k in names)
    return {
        "macro": float(macro),
        "micro": float(math.sqrt(squared / total)),
        "n": int(total),
        "fields": len(names),
    }
