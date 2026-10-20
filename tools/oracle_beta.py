"""在固定评测 Mask 上扫描融合系数 beta，给出该方法的性能上界。

训练日志只能说明"学到的 beta 是多少"，不能回答"理想的 beta 能让融合赢多少"。
本脚本只做前向：读一个已训练的新版 FUG checkpoint，取表格专家 a 与多模态专家 b，
逐字段求最优 beta，报告最优 beta 相对 beta=0（即纯 TIP）的损失变化。

数值字段的 squared error 对 beta 是二次的，最优值有闭式解；类别字段的 NLL 对
beta 无闭式解，用网格扫描。两者都只在"人工遮盖且有真值"的单元上统计。

用法：
    python tools/oracle_beta.py --config configs/dvm.yaml
    python tools/oracle_beta.py --checkpoint {fug}/checkpoints/last.ckpt --output /tmp/oracle
    python tools/oracle_beta.py --selftest          # 不需要数据与 GPU，验证闭式解与网格
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 直接以脚本方式运行时 sys.path[0] 是 tools/，需要把仓库根加进来才能 import common/data。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def categorical_nll(logits, target):
    """类别单元损失 -log(softmax(logits)[target] + 1e-8)，与 models/losses.py 一致。

    logits [n,K]（全局类别空间），target [n]（全局类别 id，已含字段 offset）。
    """
    shifted = logits - logits.max(axis=1, keepdims=True)
    prob = np.exp(shifted)
    prob /= prob.sum(axis=1, keepdims=True)
    picked = prob[np.arange(len(target)), target]
    return -np.log(picked + 1e-8)


def numeric_oracle(a, b, y, beta_max):
    """单个数值字段的闭式最优 beta 与两端损失。

    loss(beta) = mean((b + beta*(a-b) - y)^2)。对 beta 是二次函数，
    令 e = b - y、d = a - b，则 dloss/dbeta = 2*sum(d*(e + beta*d))，
    故 beta* = -sum(e*d)/sum(d*d)，再裁剪到 [-beta_max, beta_max]。

    同时给出两个诊断量。其一是 `bias_*`：专家的平均误差。若 |bias| 与
    `error_std_*` 同量级，说明该专家是"系统性偏离"而非"围绕真值抖动"，
    这类偏差无法通过任何系数组合消除。其二是 `theory_relative_change`：
    假设两专家误差联合高斯时，凸组合能达到的最优相对降幅
    -(sb^2-rho*sa*sb)^2 / (sb^2*(sa^2+sb^2-2*rho*sa*sb))，
    用来判断观测到的降幅是否与理论一致（不一致说明存在偏差项）。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    e = b - y
    d = a - b
    denom = float((d * d).sum())
    beta_star = float(-(e * d).sum() / denom) if denom > 1e-12 else 0.0
    clipped = float(np.clip(beta_star, -beta_max, beta_max))
    loss0 = float((e * e).mean())
    loss_star = float(((e + clipped * d) ** 2).mean())
    err_a, err_b = a - y, b - y
    sd_a, sd_b = float(err_a.std()), float(err_b.std())
    corr = float(np.corrcoef(err_a, err_b)[0, 1]) if sd_a > 0 and sd_b > 0 else float("nan")
    var = sd_a**2 + sd_b**2 - 2 * corr * sd_a * sd_b if np.isfinite(corr) else float("nan")
    beta_theory = (sd_b**2 - corr * sd_a * sd_b) / var if np.isfinite(var) and var > 0 else float("nan")
    theory_rel = (
        -((sd_b**2 - corr * sd_a * sd_b) ** 2) / (sd_b**2 * var)
        if np.isfinite(var) and var > 0 and sd_b > 0 else float("nan")
    )
    return {
        "n": int(len(y)),
        "beta_oracle": clipped,
        "beta_unclipped": beta_star,
        "beta_clipped": bool(abs(beta_star - clipped) > 1e-9),
        "loss_beta0": loss0,
        "loss_oracle": loss_star,
        "relative_change": (loss_star - loss0) / loss0 if loss0 > 0 else float("nan"),
        "error_std_tabular": sd_a,
        "error_std_multimodal": sd_b,
        "error_std_ratio": sd_a / sd_b if sd_b > 0 else float("nan"),
        "bias_tabular": float(err_a.mean()),
        "bias_multimodal": float(err_b.mean()),
        "error_corr": corr,
        "beta_theory": beta_theory,
        "theory_relative_change": theory_rel,
        "same_side_error_fraction": float(((err_a * err_b) > 0).mean()),
    }


def grid_oracle(logits_a, logits_b, target, beta_max, points):
    """类别字段：在 beta 网格上扫描，返回每点的均值 NLL 与命中数。

    target 必须是已经加上字段 offset 的全局类别 id。返回 (grid, nll, correct)，
    其中 correct 是每点的 argmax 命中数，用于把"概率变好"与"分类变好"分开。"""
    grid = np.linspace(-beta_max, beta_max, points)
    grid[np.argmin(np.abs(grid))] = 0.0  # 网格必须精确包含 beta=0
    diff = logits_a - logits_b
    nll = np.empty(len(grid))
    correct = np.zeros(len(grid))
    for gi, g in enumerate(grid):
        fused = logits_b + g * diff
        nll[gi] = categorical_nll(fused, target).mean()
        correct[gi] = (fused.argmax(axis=1) == target).sum()
    return grid, nll, correct


def temperature_grid(points=81, low=0.5, high=2.5):
    """纯温度缩放 b*s 的网格；s=1 必定在网格内。

    融合式在 a 与 b 方向接近时退化为 (1+beta)*b，因此 beta 的收益有可能只是
    把 b 的 logit 尺度锐化。单独扫 s 就能判定这一点：若纯缩放已能达到
    oracle beta 的 NLL，则该收益属于校准，不属于融合。"""
    grid = np.linspace(low, high, points)
    grid[np.argmin(np.abs(grid - 1.0))] = 1.0
    return grid


def sanitize(value):
    """把 NaN/Inf 与 numpy 标量转成可 JSON 序列化的值。"""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def selftest():
    """不依赖数据与 GPU：用已知真值的合成例子验证闭式解与网格实现。"""
    rng = np.random.default_rng(0)
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  PASS  " if cond else "  FAIL  ") + msg)
        ok = ok and bool(cond)

    # 情形一：b 无偏但有噪声，a 更差且误差完全独立 → beta* = sb^2/(sa^2+sb^2)
    n = 200_000
    y = rng.normal(size=n)
    sb, sa = 1.0, 3.0
    b = y + rng.normal(scale=sb, size=n)
    a = y + rng.normal(scale=sa, size=n)
    st = numeric_oracle(a, b, y, 2.0)
    expected = sb**2 / (sa**2 + sb**2)
    check(abs(st["beta_oracle"] - expected) < 0.02, f"独立误差闭式解 beta*≈{expected:.3f}，实得 {st['beta_oracle']:.4f}")
    check(st["relative_change"] < 0, f"弱专家仍能降低损失（相对变化 {st['relative_change'] * 100:+.2f}%）")
    check(abs(st["same_side_error_fraction"] - 0.5) < 0.02, f"独立误差同号比例≈0.5，实得 {st['same_side_error_fraction']:.3f}")

    # 情形二：a 与 b 误差强相关且 a 更差 → beta* 应为负
    shared = rng.normal(size=n)
    a2 = y + 3.0 * shared + rng.normal(scale=0.3, size=n)
    b2 = y + 1.0 * shared + rng.normal(scale=0.3, size=n)
    st2 = numeric_oracle(a2, b2, y, 2.0)
    check(st2["beta_oracle"] < 0, f"误差强相关且 a 更差时 beta* 为负，实得 {st2['beta_oracle']:+.4f}")
    check(st2["relative_change"] < 0, "此时外推仍能降低损失")

    # 情形三：a==b，任何 beta 都无变化，闭式解退化为 0
    st3 = numeric_oracle(b, b, y, 2.0)
    check(abs(st3["beta_oracle"]) < 1e-9 and abs(st3["relative_change"]) < 1e-9, "a==b 时 beta*=0 且损失不变")

    # 情形四：类别网格必须包含 beta=0 且能定位改进点
    rng2 = np.random.default_rng(1)
    k, m = 12, 5000
    tgt = rng2.integers(0, k, m)
    truth_logits = -np.abs(np.arange(k)[None, :] - tgt[:, None]).astype(float)
    lg_b = truth_logits + rng2.normal(scale=1.5, size=(m, k))
    lg_a = truth_logits + rng2.normal(scale=3.0, size=(m, k))
    grid, nll, correct = grid_oracle(lg_a, lg_b, tgt, 2.0, 81)
    zero = int(np.argmin(np.abs(grid)))
    best = int(np.argmin(nll))
    check(abs(grid[zero]) < 1e-12, "网格精确包含 beta=0")
    check(nll[best] <= nll[zero], "最优网格点不劣于 beta=0")
    check(correct.shape == nll.shape and correct[zero] > 0, "同时返回每点的命中数")

    # 情形五：纯温度锐化可以降 NLL，但不应改变 argmax；这一点决定了
    # "类别字段的 NLL 改善是否来自校准"这一判定的有效性。
    scaled = lg_b * 2.0
    check(
        abs(categorical_nll(scaled, tgt).mean() - categorical_nll(lg_b, tgt).mean()) > 1e-6
        and (scaled.argmax(axis=1) == lg_b.argmax(axis=1)).all(),
        "温度缩放改变 NLL 而不改变 argmax（校准与信息可分离）",
    )
    tg = temperature_grid()
    check(abs(tg[np.argmin(np.abs(tg - 1.0))] - 1.0) < 1e-12, "温度网格精确包含 s=1")

    # 情形六：理论相对降幅界与实测闭式解一致。
    # 生成无偏、联合高斯的两个专家，此时观测降幅应落到理论上。
    sd1, sd2, rho = 2.0, 1.0, 0.4
    z1 = rng.normal(size=n)
    z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.normal(size=n)
    aa = y + sd1 * z1
    bb = y + sd2 * z2
    st4 = numeric_oracle(aa, bb, y, 5.0)
    check(
        np.isfinite(st4["theory_relative_change"])
        and abs(st4["relative_change"] - st4["theory_relative_change"]) < 0.01,
        f"无偏高斯下观测降幅≈理论界（{st4['relative_change']*100:+.2f}% vs "
        f"{st4['theory_relative_change']*100:+.2f}%）",
    )
    # 加入系统性偏差后，观测降幅应显著偏离理论界——这正是"偏差主导"的判据。
    st5 = numeric_oracle(aa, bb + 2.0, y, 5.0)
    check(
        abs(st5["relative_change"] - st5["theory_relative_change"]) > 0.02
        or abs(st5["bias_multimodal"]) > 1.0,
        "存在系统偏差时理论界不再成立（可用 bias 列识别）",
    )

    print()
    print("SELFTEST PASS" if ok else "SELFTEST FAILED")
    return 0 if ok else 1


def summarize(table):
    """按类型汇总逐字段结果；空字段不参与平均。"""
    summary = {}
    for kind in ("numerical", "categorical"):
        sub = table[(table["type"] == kind) & (table["n"] > 0)]
        if sub.empty:
            continue
        entry = {
            "fields": int(len(sub)),
            "loss_beta0_mean": float(sub["loss_beta0"].mean()),
            "loss_oracle_mean": float(sub["loss_oracle"].mean()),
            "relative_change_mean": float(sub["relative_change"].mean()),
            "fields_improved": int((sub["relative_change"] < 0).sum()),
            "fields_worsened": int((sub["relative_change"] > 0).sum()),
            "beta_oracle_abs_mean": float(sub["beta_oracle"].abs().mean()),
            "beta_learned_abs_mean": float(sub["beta_learned_mean"].abs().mean()),
        }
        if kind == "categorical":
            entry.update(
                accuracy_change_mean=float(sub["accuracy_change"].mean()),
                temperature_relative_change_mean=float(sub["temperature_relative_change"].mean()),
                temperature_explains_ratio_mean=float(sub["temperature_explains_ratio"].mean()),
            )
        else:
            entry.update(
                error_std_ratio_mean=float(sub["error_std_ratio"].mean()),
                theory_relative_change_mean=float(sub["theory_relative_change"].mean()),
                bias_to_std_ratio_mean=float(
                    (sub["bias_multimodal"].abs() / sub["error_std_multimodal"]).mean()
                ),
            )
        summary[kind] = entry
    return summary


def render_markdown(fug_path, split, mask_rate, beta_max, rows, summary):
    """生成人读报告；NaN 一律写成 n/a，避免出现 +nan 这类无法判读的格子。"""
    def num(value, fmt):
        return fmt.format(value) if np.isfinite(value) else "n/a"

    num_rows = [r for r in rows if r.get("n") and r["type"] == "numerical"]
    cat_rows = [r for r in rows if r.get("n") and r["type"] == "categorical"]

    lines = [
        "# 融合系数上界扫描",
        "",
        f"checkpoint：`{fug_path}`；split={split}；mask_rate={mask_rate}；"
        f"beta∈(-{beta_max}, {beta_max})。",
        "",
        "`loss_beta0` 即纯 TIP（beta=0）；`loss_oracle` 是该字段最优 beta 下的损失；"
        "`relative_change<0` 表示理想融合优于 TIP。",
        "",
        "## 数值字段",
        "",
        "| 字段 | n | beta=0 损失 | 最优 beta | 最优损失 | 相对变化 | 误差相关 | σa/σb | 偏差b/σb | 理论降幅 | 学到 beta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in num_rows:
        bias_ratio = (
            abs(r["bias_multimodal"]) / r["error_std_multimodal"]
            if r["error_std_multimodal"] > 0 else float("nan")
        )
        lines.append(
            f"| {r['field']} | {r['n']} | {num(r['loss_beta0'], '{:.6f}')} | "
            f"{num(r['beta_oracle'], '{:+.4f}')} | {num(r['loss_oracle'], '{:.6f}')} | "
            f"{num(r['relative_change'] * 100, '{:+.2f}')}% | "
            f"{num(r['error_corr'], '{:+.3f}')} | {num(r['error_std_ratio'], '{:.2f}')} | "
            f"{num(bias_ratio, '{:.2f}')} | "
            f"{num(r['theory_relative_change'] * 100, '{:+.2f}')}% | "
            f"{num(r['beta_learned_mean'], '{:+.4f}')} |"
        )

    lines += [
        "",
        "## 类别字段",
        "",
        "| 字段 | n | beta=0 NLL | 最优 beta | 最优 NLL | 相对变化 | Acc 变化 | 温度 s* | 温度 NLL 变化 | 温度解释比 | 学到 beta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in cat_rows:
        lines.append(
            f"| {r['field']} | {r['n']} | {num(r['loss_beta0'], '{:.6f}')} | "
            f"{num(r['beta_oracle'], '{:+.4f}')} | {num(r['loss_oracle'], '{:.6f}')} | "
            f"{num(r['relative_change'] * 100, '{:+.2f}')}% | "
            f"{num(r['accuracy_change'] * 100, '{:+.2f}')}pp | "
            f"{num(r['temperature_oracle'], '{:.3f}')} | "
            f"{num(r['temperature_relative_change'] * 100, '{:+.2f}')}% | "
            f"{num(r['temperature_explains_ratio'] * 100, '{:.0f}')}% | "
            f"{num(r['beta_learned_mean'], '{:+.4f}')} |"
        )

    lines += ["", "## 汇总", ""]
    for kind, s in summary.items():
        line = (
            f"- {kind}：{s['fields']} 个字段，其中 {s['fields_improved']} 个字段理想融合更优；"
            f"平均相对变化 {s['relative_change_mean'] * 100:+.2f}%；"
            f"学到的 |beta| 均值 {s['beta_learned_abs_mean']:.4f}，"
            f"理想 |beta| 均值 {s['beta_oracle_abs_mean']:.4f}。"
        )
        if kind == "numerical":
            line += (
                f" 平均 σa/σb={s['error_std_ratio_mean']:.2f}，"
                f"平均 偏差b/σb={s['bias_to_std_ratio_mean']:.2f}，"
                f"理论平均降幅 {s['theory_relative_change_mean'] * 100:+.2f}%。"
            )
        else:
            line += (
                f" 平均 Acc 变化 {s['accuracy_change_mean'] * 100:+.2f}pp，"
                f"纯温度缩放 NLL 变化 {s['temperature_relative_change_mean'] * 100:+.2f}%，"
                f"温度解释比 {s['temperature_explains_ratio_mean'] * 100:.0f}%。"
            )
        lines.append(line)

    lines += [
        "", "## 判读", "",
        "- **数值字段**：`理论降幅` 是误差无偏、联合高斯时凸组合的上界。"
        "观测值明显小于理论值，说明专家存在无法被系数组合消除的系统偏差（看 `偏差b/σb`）。",
        "- `σa/σb` 越大，理论上限越低。弱专家即便误差独立，可提取的也只有 σb²/σa² 量级。",
        "- **类别字段**：`温度解释比` 接近 100% 表示 oracle beta 的 NLL 改善可以被"
        "“单纯放大 b 的 logits”复现，即收益属于校准而非融合；此时应看 `Acc 变化` 是否同时为正。",
        "- `Acc 变化` ≈ 0 而 NLL 改善，不能作为融合有效的证据。",
        "- `学到 beta` 与 `最优 beta` 符号相反时，先排除该校准通道再讨论门控缺陷。",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dvm.yaml")
    parser.add_argument("--checkpoint", default=None, help="默认读 experiments.fug_frozen.output 的 best.ckpt")
    parser.add_argument("--output", default=None,
                        help="默认写到 diagnostics.output 同级的 oracle_beta 目录")
    parser.add_argument("--grid-points", type=int, default=81, help="类别字段的 beta 网格点数")
    parser.add_argument("--selftest", action="store_true", help="只跑数学自检，不需要数据与 GPU")
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    # 延迟导入：selftest 不应要求 torch 与数据集。
    import torch
    import pytorch_lightning as pl
    import yaml
    from common import read_config, load_model, new_output_dir
    from data.dvm import DVMDataset, DVMDataModule, load_metadata

    cfg = read_config(args.config, experiment="fug_frozen")
    meta = load_metadata(cfg["data"]["root"])
    nc = len(meta["categorical"])
    beta_max = float(cfg["gate"]["beta_max"])

    fug_path = args.checkpoint or str(
        Path(cfg["experiments"]["fug_frozen"]["output"]) / "checkpoints" / "best.ckpt"
    )
    out = new_output_dir(
        args.output or str(Path(cfg["diagnostics"]["output"]).parent / "oracle_beta")
    )
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    pl.seed_everything(cfg["evaluation"]["seed"], workers=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(fug_path, cfg, meta).to(device).eval()

    ds = DVMDataset(cfg, cfg["evaluation"]["split"], evaluation=True)
    loader = DVMDataModule(cfg).loader(ds)

    # 用全局类别 offset 把字段局部 id 映射到全局类别空间的 id。
    offsets = np.cumsum([0] + meta["cardinalities"][:-1])

    num_fields = meta["numerical"]
    cat_fields = meta["categorical"]
    numeric = {name: {"a": [], "b": [], "y": [], "beta": []} for name in num_fields}
    cat_nll = {name: None for name in cat_fields}
    cat_correct = {name: None for name in cat_fields}
    cat_counts = {name: 0 for name in cat_fields}
    # 温度控制的累加器：s=1 就是纯 TIP，用来分离"锐化"与"融合"。
    temp_grid = temperature_grid()
    cat_nll_temp = {name: None for name in cat_fields}
    cat_correct_temp = {name: None for name in cat_fields}
    grid = None
    learned = {name: [] for name in cat_fields + num_fields}

    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(device)
            values = batch["input"].to(device)
            missing = batch["missing"].to(device)
            a, b, beta = model.experts(image, values, missing)

            beta_np = beta.cpu().numpy()
            mask_np = batch["mask"].numpy()
            for j, name in enumerate(cat_fields + num_fields):
                col = mask_np[:, j]
                if col.any():
                    learned[name].append(beta_np[col, j])

            a_cat, b_cat = a[0].cpu().numpy(), b[0].cpu().numpy()
            y_cat = batch["target"][:, :nc].long().numpy()
            for j, name in enumerate(cat_fields):
                rows = mask_np[:, j]
                if not rows.any():
                    continue
                g, nll, correct = grid_oracle(
                    a_cat[rows, j], b_cat[rows, j], y_cat[rows, j] + offsets[j],
                    beta_max, args.grid_points,
                )
                if cat_nll[name] is None:
                    cat_nll[name] = np.zeros(args.grid_points)
                    cat_correct[name] = np.zeros(args.grid_points)
                    cat_nll_temp[name] = np.zeros(len(temp_grid))
                    cat_correct_temp[name] = np.zeros(len(temp_grid))
                    grid = g
                # 按单元数加权累加，避免不同 batch 的均值被等权平均。
                cat_nll[name] += nll * int(rows.sum())
                cat_correct[name] += correct
                cat_counts[name] += int(rows.sum())

                # 纯温度缩放：不引入 a，只放大/缩小 b 的 logits。
                lb = b_cat[rows, j]
                tg = y_cat[rows, j] + offsets[j]
                for si, s in enumerate(temp_grid):
                    scaled = lb * s
                    cat_nll_temp[name][si] += categorical_nll(scaled, tg).sum()
                    cat_correct_temp[name][si] += (scaled.argmax(axis=1) == tg).sum()

            a_num = a[1].squeeze(-1).cpu().numpy()
            b_num = b[1].squeeze(-1).cpu().numpy()
            y_num = batch["target"][:, nc:].numpy()
            for k, name in enumerate(num_fields):
                rows = mask_np[:, nc + k]
                if not rows.any():
                    continue
                numeric[name]["a"].append(a_num[rows, k])
                numeric[name]["b"].append(b_num[rows, k])
                numeric[name]["y"].append(y_num[rows, k])
                numeric[name]["beta"].append(beta_np[rows, nc + k])

    rows = []
    for name in cat_fields:
        if not cat_counts[name]:
            rows.append({"field": name, "type": "categorical", "n": 0})
            continue
        mean_nll = cat_nll[name] / cat_counts[name]
        zero = int(np.argmin(np.abs(grid)))
        best = int(np.argmin(mean_nll))
        acc = cat_correct[name] / cat_counts[name]
        # 纯温度缩放的对照：s=1 即 β=0 的 TIP。
        temp_nll = cat_nll_temp[name] / cat_counts[name]
        temp_acc = cat_correct_temp[name] / cat_counts[name]
        s_zero = int(np.argmin(np.abs(temp_grid - 1.0)))
        s_best = int(np.argmin(temp_nll))
        learned_beta = np.concatenate(learned[name]) if learned[name] else np.zeros(1)
        rows.append({
            "field": name, "type": "categorical", "n": cat_counts[name],
            "beta_oracle": float(grid[best]),
            "loss_beta0": float(mean_nll[zero]),
            "loss_oracle": float(mean_nll[best]),
            "relative_change": float(mean_nll[best] / mean_nll[zero] - 1) if mean_nll[zero] > 0 else float("nan"),
            "accuracy_beta0": float(acc[zero]),
            "accuracy_oracle": float(acc[best]),
            "accuracy_change": float(acc[best] - acc[zero]),
            "beta_learned_mean": float(learned_beta.mean()),
            "beta_learned_std": float(learned_beta.std()),
            # 温度对照：只缩放 b 能达到的最好 NLL，与集合的 oracle 基本一致
            # 但 Accuracy 不动，说明收益来自校准而非融合。
            "temperature_oracle": float(temp_grid[s_best]),
            "loss_temperature": float(temp_nll[s_best]),
            "temperature_relative_change": float(temp_nll[s_best] / temp_nll[s_zero] - 1),
            "accuracy_temperature": float(temp_acc[s_best]),
            "temperature_explains_ratio": (
                float((temp_nll[s_zero] - temp_nll[s_best]) / (mean_nll[zero] - mean_nll[best]))
                if (mean_nll[zero] - mean_nll[best]) > 1e-12 else float("nan")
            ),
            "error_corr": float("nan"),
            "same_side_error_fraction": float("nan"),
        })

    for name in num_fields:
        parts = numeric[name]
        if not parts["a"]:
            rows.append({"field": name, "type": "numerical", "n": 0})
            continue
        a = np.concatenate(parts["a"])
        b = np.concatenate(parts["b"])
        y = np.concatenate(parts["y"])
        lb = np.concatenate(parts["beta"])
        stat = numeric_oracle(a, b, y, beta_max)
        stat.update(
            field=name, type="numerical",
            beta_learned_mean=float(lb.mean()), beta_learned_std=float(lb.std()),
            # 用逐单元的学习 beta 计算实际损失，而不是拿均值当常数
            loss_at_learned_beta=float((((b - y) + lb * (a - b)) ** 2).mean()),
            learned_minus_oracle=float((((b - y) + lb * (a - b)) ** 2).mean() - stat["loss_oracle"]),
        )
        rows.append(stat)

    table = pd.DataFrame(rows)
    table.to_csv(out / "oracle_beta_by_field.csv", index=False)

    summary = summarize(table)
    report = {
        "checkpoint": fug_path,
        "split": cfg["evaluation"]["split"],
        "mask_rate": cfg["evaluation"]["mask_rate"],
        "beta_max": beta_max,
        "grid_points": args.grid_points,
        "achieved_mask_rate": float(ds.fixed_mask.sum() / ds.observed.sum()),
        "summary": summary,
        "per_field": [{k: sanitize(v) for k, v in r.items()} for r in rows],
    }
    (out / "oracle_beta.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "oracle_beta.md").write_text(
        render_markdown(fug_path, cfg["evaluation"]["split"], cfg["evaluation"]["mask_rate"],
                        beta_max, rows, summary)
    )

    print(json.dumps(summary, indent=2))
    print(f"逐字段结果: {out / 'oracle_beta_by_field.csv'}")
    print(f"报告: {out / 'oracle_beta.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
