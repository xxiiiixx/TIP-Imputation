"""诊断：图像侧到底能为表格提供哪些字段（E0）。

背景：TIP 的下游任务是**表格缺失补全**——表格可能缺很多，图像是完整的。
所以真正要紧的量不是「表格里有多少图看不到的信息」（表格侧天然饱和，问不出东西），
而是「每个字段能从图像里恢复多少」，也就是图像能为表格补上什么。

对 17 个字段逐个拟合线性探针，图像侧报 R²（数值）或 acc / macro-F1（类别），
并给出两个参照：

  · 随机初始化编码器：同架构、不加载权重。训练后的特征若与它持平，
    说明这个字段不是「学出来的视觉语义」，探针只是读到了图像统计量。
  · 多数类 / 均值基线：类别字段报多数类占比，数值字段的 R² 本身即以均值为基准。

`可学性 = 训练后 - 随机初始化`，它才是「图像确实提供了这个字段」的证据。
可选 `--with-table` 另外跑一遍表格侧，仅作天花板检查（嵌入是否无损），不参与判定。

只读工具：不训练、不改数据集，输出 JSON。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/dvm.yaml")
    p.add_argument("--checkpoint", required=True, help="预训练权重（如 runs/tip_complete_v3/checkpoints/best.ckpt）")
    p.add_argument("--train-split", default="train")
    p.add_argument("--test-split", default="test")
    p.add_argument("--train-limit", type=int, default=40000, help="训练集编码上限，0 表示全部")
    p.add_argument("--test-limit", type=int, default=20000, help="测试集编码上限，0 表示全部")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--delta", type=float, default=0.10, help="判定「图像确实提供了该字段」的可学性阈值")
    p.add_argument("--with-table", action="store_true", help="另外跑表格侧，仅作天花板检查")
    p.add_argument("--no-random-baseline", action="store_true", help="跳过随机初始化编码器（省一半时间）")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", dest="json_path", default=None)
    return p.parse_args()


def load_deps():
    try:
        import torch
        import yaml
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.metrics import accuracy_score, f1_score, r2_score
        from sklearn.preprocessing import StandardScaler
        from torch.utils.data import DataLoader
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"缺少依赖 {exc.name}。请先激活训练环境（torch / scikit-learn / pyyaml）。"
        ) from exc
    from common import load_model, make_model
    from data.dvm import load_metadata
    from data.tipbag_data import TIPBagDataset, collate_bags

    return {
        "torch": torch,
        "yaml": yaml,
        "DataLoader": DataLoader,
        "TIPBagDataset": TIPBagDataset,
        "collate_bags": collate_bags,
        "load_metadata": load_metadata,
        "load_model": load_model,
        "make_model": make_model,
        "Ridge": Ridge,
        "LogisticRegression": LogisticRegression,
        "StandardScaler": StandardScaler,
        "r2_score": r2_score,
        "accuracy_score": accuracy_score,
        "f1_score": f1_score,
    }


def encode(model, dataset, deps, device, limit, batch_size, workers, torch, with_table):
    """编码一侧数据集：图像特征（必取），表格特征（可选）。"""
    loader = deps["DataLoader"](
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=deps["collate_bags"],
    )
    img, tab, target, natural = [], [], [], []
    seen = 0
    with torch.no_grad():
        for batch in loader:
            # 一条记录一个样本；探针只用首图，与官方一图一表口径一致。
            image = batch["images"][:, 0].to(device)
            zi, f = model.image(image)
            img.append(torch.cat([zi, f.mean((2, 3))], dim=1).float().cpu().numpy())
            if with_table:
                # 只按天然缺失遮挡：该数据集没有天然缺失时等价于完整表格，
                # 这与 ITC 分支的训练条件一致（models/tipbag.py:75 用 natural，不用 missing）。
                nat = batch["natural"].to(device)
                values = batch["target"].to(device).clone()
                values[nat] = 0
                t = model.encoder_tabular(values, nat, nat)
                zt = model.projector_tabular(t[:, 0])
                tab.append(torch.cat([zt, t[:, 0]], dim=1).float().cpu().numpy())
            target.append(batch["target"].numpy())
            natural.append(batch["natural"].numpy())
            seen += len(image)
            if limit and seen >= limit:
                break
    if not img:
        raise SystemExit("没有编码到任何样本，检查 --train-split/--test-split 与数据路径。")
    out = {
        "img": np.concatenate(img)[: limit or None],
        "target": np.concatenate(target)[: limit or None],
        "natural": np.concatenate(natural)[: limit or None],
    }
    if with_table:
        out["tab"] = np.concatenate(tab)[: limit or None]
    return out


def fit_probe(kind, X_tr, y_tr, X_te, y_te, deps):
    scaler = deps["StandardScaler"]().fit(X_tr)
    X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)
    if kind == "numerical":
        reg = deps["Ridge"](alpha=1.0).fit(X_tr, y_tr)
        return float(deps["r2_score"](y_te, reg.predict(X_te)))
    clf = deps["LogisticRegression"](max_iter=2000, C=1.0, n_jobs=-1).fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    return float(deps["accuracy_score"](y_te, pred)), float(
        deps["f1_score"](y_te, pred, average="macro", zero_division=0)
    )


def probe_field(field, kind, sides, deps):
    """单字段探针：在 train 上拟合、在 test 上评估，返回各侧指标。"""
    j = field["index"]
    keep_tr = ~sides["train"]["natural"][:, j]
    keep_te = ~sides["test"]["natural"][:, j]
    if keep_tr.sum() < 200 or keep_te.sum() < 100:
        return None
    y_tr = sides["train"]["target"][keep_tr, j]
    y_te = sides["test"]["target"][keep_te, j]
    if kind == "categorical" and len(np.unique(y_tr)) < 2:
        return None

    row = {"field": field["name"], "kind": kind, "n_train": int(keep_tr.sum()), "n_test": int(keep_te.sum())}
    for side, key in (("img", "img"), ("random", "random"), ("tab", "tab")):
        if key not in sides["train"]:
            continue
        scored = fit_probe(kind, sides["train"][key][keep_tr], y_tr, sides["test"][key][keep_te], y_te, deps)
        if kind == "numerical":
            row[f"{side}_r2"] = scored
        else:
            row[f"{side}_acc"], row[f"{side}_f1"] = scored

    metric = "r2" if kind == "numerical" else "acc"
    if f"img_{metric}" in row:
        row["supply"] = row[f"img_{metric}"]
        if f"random_{metric}" in row:
            row["learned"] = row[f"img_{metric}"] - row[f"random_{metric}"]
    if kind == "categorical":
        _, counts = np.unique(y_tr, return_counts=True)
        row["majority"] = float(counts.max() / counts.sum())
    else:
        row["majority"] = 0.0
    return row


def main():
    args = parse()
    deps = load_deps()
    torch = deps["torch"]

    from common import read_config

    cfg = read_config(REPO_ROOT / args.config)
    meta = deps["load_metadata"](cfg["data"]["root"])
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    model = deps["load_model"](args.checkpoint, cfg, meta).to(device).eval()
    sides = {"train": None, "test": None}
    for tag, split, limit in (
        ("train", args.train_split, args.train_limit),
        ("test", args.test_split, args.test_limit),
    ):
        ds = deps["TIPBagDataset"](cfg, split, evaluation=True)
        sides[tag] = encode(
            model, ds, deps, device, limit, args.batch_size, args.workers, torch, args.with_table
        )
        print(f"{split}: {len(sides[tag]['target'])} 条已编码", flush=True)

    if not args.no_random_baseline:
        torch.manual_seed(cfg.get("seed", 2022))
        baseline = deps["make_model"](cfg, meta).to(device).eval()
        for tag, split, limit in (
            ("train", args.train_split, args.train_limit),
            ("test", args.test_split, args.test_limit),
        ):
            ds = deps["TIPBagDataset"](cfg, split, evaluation=True)
            enc = encode(
                baseline, ds, deps, device, limit, args.batch_size, args.workers, torch, False
            )
            sides[tag]["random"] = enc["img"]
            print(f"{split}: 随机初始化基线已编码", flush=True)

    names = meta["categorical"] + meta["numerical"]
    fields = [
        {"name": n, "index": j, "kind": "categorical" if j < len(meta["categorical"]) else "numerical"}
        for j, n in enumerate(names)
    ]

    rows = []
    for field in fields:
        row = probe_field(field, field["kind"], sides, deps)
        if row is None:
            print(f"  跳过 {field['name']}（样本不足或类别过少）", flush=True)
            continue
        rows.append(row)
        metric = "r2" if row["kind"] == "numerical" else "acc"
        line = f"  {row['field']:<16} 图像 {row[f'img_{metric}']:+.3f}"
        if f"random_{metric}" in row:
            line += f"  随机 {row[f'random_{metric}']:+.3f}  可学性 {row['learned']:+.3f}"
        if f"tab_{metric}" in row:
            line += f"  表格 {row[f'tab_{metric}']:+.3f}"
        line += f"  多数类 {row['majority']:.3f}"
        print(line, flush=True)

    supplied = [r for r in rows if r.get("learned", 0.0) >= args.delta]
    weak = [r for r in rows if r.get("learned", 0.0) < args.delta]
    summary = {
        "fields": len(rows),
        "image_supplies": [r["field"] for r in supplied],
        "image_cannot_supply": [r["field"] for r in weak],
        "mean_supply": float(np.mean([r["supply"] for r in rows])) if rows else 0.0,
        "mean_learned": float(np.mean([r.get("learned", 0.0) for r in rows])) if rows else 0.0,
        "threshold": args.delta,
    }
    summary["verdict"] = (
        f"图像可提供的字段 {len(supplied)} 个：{', '.join(summary['image_supplies'])}"
        if supplied
        else "图像侧几乎没有可提供的字段，多图补全表格的前提不成立"
    )
    out = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "rows": rows,
        "summary": summary,
    }
    print("\n" + summary["verdict"])
    print(f"平均可学性 {summary['mean_learned']:+.3f}，平均可见度 {summary['mean_supply']:+.3f}")
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写出 {args.json_path}")


if __name__ == "__main__":
    main()
