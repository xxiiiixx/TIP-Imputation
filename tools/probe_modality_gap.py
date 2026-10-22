"""诊断：量化「表格」与「图像」之间的信息不对称。

对 DVM 的 17 个字段逐个拟合线性探针，比较两侧嵌入能解释多少：
  · 表格侧：[projector_tabular 输出, Transformer 首 token]
  · 图像侧：[projector_imaging 输出, ResNet 池化特征]
训练集拟合、测试集评估。表格侧高、图像侧低的字段 = **表格私有信息**
（价格、里程这类图里看不到的量）。这是"共享/特有解耦"方案的动机依据：
若这类字段足够多，强制图像去对齐它们就是在稀释共享表示。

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
    p.add_argument("--gap", type=float, default=0.15, help="判定「表格私有」的 R² 差值阈值")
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
    from common import load_model
    from data.dvm import DVMDataset, load_metadata

    return {
        "torch": torch,
        "yaml": yaml,
        "DataLoader": DataLoader,
        "DVMDataset": DVMDataset,
        "load_metadata": load_metadata,
        "load_model": load_model,
        "Ridge": Ridge,
        "LogisticRegression": LogisticRegression,
        "StandardScaler": StandardScaler,
        "r2_score": r2_score,
        "accuracy_score": accuracy_score,
        "f1_score": f1_score,
    }


def encode(model, dataset, deps, device, limit, batch_size, workers, torch):
    """把一侧数据集编码成 (表格侧向量, 图像侧向量, 原始表格值, 已观测 mask)。"""
    loader = deps["DataLoader"](
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers
    )
    tab, img, target, natural = [], [], [], []
    seen = 0
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            zi, f = model.image(image)
            # 探针要用"完整观测的表格"，所以只按天然缺失遮挡，不施加人工 mask，
            # 否则编码器看到的是被评测协议挖空 30% 的表格，会低估表格侧上限。
            nat = batch["natural"].to(device)
            values = batch["target"].to(device).clone()
            values[nat] = 0
            t = model.encoder_tabular(values, nat, nat)
            zt = model.projector_tabular(t[:, 0])
            tab.append(torch.cat([zt, t[:, 0]], dim=1).float().cpu().numpy())
            img.append(torch.cat([zi, f.mean((2, 3))], dim=1).float().cpu().numpy())
            target.append(batch["target"].numpy())
            natural.append(batch["natural"].numpy())
            seen += len(image)
            if limit and seen >= limit:
                break
    if not tab:
        raise SystemExit("没有编码到任何样本，检查 --train-split/--test-split 与数据路径。")
    out = {
        "tab": np.concatenate(tab)[: limit or None],
        "img": np.concatenate(img)[: limit or None],
        "target": np.concatenate(target)[: limit or None],
        "natural": np.concatenate(natural)[: limit or None],
    }
    return out


def probe_field(field, kind, train, test, deps, seed=2022):
    """单字段探针：训练集拟合、测试集评估。返回两侧指标与基线。"""
    j = field["index"]
    keep_tr = ~train["natural"][:, j]
    keep_te = ~test["natural"][:, j]
    if keep_tr.sum() < 200 or keep_te.sum() < 100:
        return None
    y_tr = train["target"][keep_tr, j]
    y_te = test["target"][keep_te, j]
    if kind == "categorical":
        # 类别数过少的字段无判别价值，仍记录但不参与结论
        if len(np.unique(y_tr)) < 2:
            return None
    result = {"field": field["name"], "kind": kind, "n_train": int(keep_tr.sum()), "n_test": int(keep_te.sum())}
    for side in ("tab", "img"):
        X_tr = train[side][keep_tr]
        X_te = test[side][keep_te]
        scaler = deps["StandardScaler"]().fit(X_tr)
        X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)
        if kind == "numerical":
            reg = deps["Ridge"](alpha=1.0).fit(X_tr, y_tr)
            pred = reg.predict(X_te)
            result[f"{side}_r2"] = float(deps["r2_score"](y_te, pred))
        else:
            clf = deps["LogisticRegression"](max_iter=2000, C=1.0, n_jobs=-1).fit(X_tr, y_tr)
            pred = clf.predict(X_te)
            result[f"{side}_acc"] = float(deps["accuracy_score"](y_te, pred))
            result[f"{side}_f1"] = float(
                deps["f1_score"](y_te, pred, average="macro", zero_division=0)
            )
    key = "r2" if kind == "numerical" else "acc"
    result["gap"] = result[f"tab_{key}"] - result[f"img_{key}"]
    if kind == "categorical":
        values, counts = np.unique(y_tr, return_counts=True)
        result["majority"] = float(counts.max() / counts.sum())
    else:
        result["majority"] = 0.0
    return result


def main():
    args = parse()
    deps = load_deps()
    torch = deps["torch"]
    import yaml as _yaml

    cfg = _yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    root = cfg["data"]["root"]
    meta = deps["load_metadata"](root)
    model = deps["load_model"](args.checkpoint, cfg, meta)
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    model = model.to(device).eval()

    splits = {}
    for tag, split, limit in (
        ("train", args.train_split, args.train_limit),
        ("test", args.test_split, args.test_limit),
    ):
        ds = deps["DVMDataset"](cfg, split, evaluation=True)
        splits[tag] = encode(
            model, ds, deps, device, limit, args.batch_size, args.workers, torch
        )
        print(f"{split}: {len(splits[tag]['target'])} 条已编码", flush=True)

    names = meta["categorical"] + meta["numerical"]
    fields = [
        {"name": n, "index": j, "kind": "categorical" if j < len(meta["categorical"]) else "numerical"}
        for j, n in enumerate(names)
    ]
    rows = []
    for field in fields:
        row = probe_field(field, field["kind"], splits["train"], splits["test"], deps)
        if row is None:
            print(f"  跳过 {field['name']}（样本不足）", flush=True)
            continue
        rows.append(row)
        key = "r2" if row["kind"] == "numerical" else "acc"
        print(
            f"  {row['field']:<16} {key} 表格 {row[f'tab_{key}']:+.3f}  图像 {row[f'img_{key}']:+.3f}  "
            f"差 {row['gap']:+.3f}",
            flush=True,
        )

    private = [r for r in rows if r["gap"] >= args.gap]
    shared = [r for r in rows if r["gap"] < args.gap]
    summary = {
        "fields": len(rows),
        "table_private": [r["field"] for r in private],
        "shared": [r["field"] for r in shared],
        "mean_gap": float(np.mean([r["gap"] for r in rows])) if rows else 0.0,
        "max_gap": float(np.max([r["gap"] for r in rows])) if rows else 0.0,
    }
    summary["verdict"] = (
        f"表格私有字段 {len(private)} 个（≥3 支持解耦方案）"
        if len(private) >= 3
        else "表格私有字段不足 3 个，解耦动机弱，建议改用表格条件化聚合"
    )
    out = {"config": args.config, "checkpoint": args.checkpoint, "threshold": args.gap, "rows": rows, "summary": summary}
    print("\n" + summary["verdict"])
    print(f"平均差 {summary['mean_gap']:+.3f}，最大差 {summary['max_gap']:+.3f}")
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写出 {args.json_path}")


if __name__ == "__main__":
    main()
