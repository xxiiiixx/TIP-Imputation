"""S1 诊断：视角结构与 bag 内图像冗余。

只读，不改任何数据。回答两个问题：

1. `Predicted_viewpoint` 在筛选后的记录里是什么分布？同一记录的多张图是否只是
   同一视角的重复（若如此，多图没有"视角互补"可言，H2 直接死）。
2. bag 内的图像彼此有多像？用颜色直方图余弦做代理（不需要模型）：若 bag 内相似度
   与跨 bag 相似度几乎相同，说明"多图"本身就是重复证据，均值池化只是多算几遍。

用法（在仓库根目录）：

    python tools/inspect_viewpoints.py --config configs/dvm_bag.yaml \
        --json /backup01/caiwang/DVM/s1_viewpoints.json

    # 只看视角结构，跳过读图（更快）
    python tools/inspect_viewpoints.py --mode viewpoints
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import read_config  # noqa: E402

IMAGE_TABLE = "Image_table.csv"


def read_image_table(raw_root):
    """直接读原始 Image_table（不 import prepare：那条链会连带拉进 torch/sklearn）。"""
    return pd.read_csv(Path(raw_root) / IMAGE_TABLE)


def read_manifest(root, split):
    """只读 manifest（不需要 torch：data.dvm 会连带导入 torch，这里不碰它）。"""
    return pd.read_csv(Path(root) / f"{split}_manifest.csv", dtype=str, keep_default_na=False)


BINS = 8


def surviving_ids(root, splits=("train", "val", "test")):
    """预处理产物里真正留下来的 Adv_ID（最终样本集，不是 Image_table 全集）。"""
    ids = set()
    for split in splits:
        manifest = read_manifest(root, split)
        if "adv_id" in manifest.columns:
            ids.update(manifest["adv_id"].astype(str))
        else:  # 1:1 产物没有 adv_id 列，用 sample_id 的前两段还原
            ids.update(manifest["sample_id"].astype(str).str.split("$$").str[:2].str.join("$$"))
    return ids


def viewpoint_stats(cfg_path):
    cfg = read_config(cfg_path)
    data = cfg["data"]
    raw = Path(cfg["prepare"]["raw_root"])
    images = read_image_table(raw)
    images = images.copy()
    images["Adv_ID"] = images["Image_ID"].astype(str).str.split("$$", regex=False).str[:2].str.join("$$")
    keep = surviving_ids(data["root"])
    sub = images[images["Adv_ID"].isin(keep)]

    views = sub["Predicted_viewpoint"].astype("object")
    filled = views.fillna("<空>").astype(str)
    marginal = Counter(filled.tolist())

    groups = sub.assign(_v=filled).groupby("Adv_ID")["_v"]
    per_record = groups.apply(lambda s: tuple(sorted(s)))
    n_distinct = per_record.apply(lambda t: len(set(t)))
    n_images = per_record.apply(len)

    combos = Counter(per_record.tolist())
    single_view = float((n_distinct == 1).mean()) if len(per_record) else float("nan")

    return {
        "records": int(len(per_record)),
        "images": int(len(sub)),
        "images_per_record_mean": float(n_images.mean()) if len(per_record) else None,
        "viewpoint_marginal_top": marginal.most_common(12),
        "distinct_viewpoints_per_record": {
            str(k): int(v) for k, v in n_distinct.value_counts().sort_index().items()
        },
        "share_records_all_same_viewpoint": single_view,
        "top_combinations": [
            {"combination": list(c), "records": n} for c, n in combos.most_common(10)
        ],
        "empty_viewpoint_share": float((filled == "<空>").mean()) if len(filled) else None,
    }


def histogram(path, bins=BINS):
    arr = np.load(path, allow_pickle=False)
    flat = arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr.reshape(-1, 1)
    out = []
    for c in range(min(3, flat.shape[1])):
        h, _ = np.histogram(flat[:, c], bins=bins, range=(0, 255))
        out.append(h)
    vec = np.concatenate(out).astype(np.float64)
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def redundancy_stats(cfg_path, max_records=400, seed=2022):
    cfg = read_config(cfg_path)
    data = cfg["data"]
    manifest = read_manifest(data["root"], "train")
    if "adv_id" not in manifest.columns:
        raise SystemExit("冗余统计需要 bag 产物（manifest 里有 adv_id 列）")
    adv = manifest["adv_id"].astype(str).tolist()
    paths = manifest["image_npy"].tolist()
    groups = {}
    for row, key in enumerate(adv):
        groups.setdefault(key, []).append(row)
    eligible = [k for k, v in groups.items() if len(v) >= 2]
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(eligible), size=min(max_records, len(eligible)), replace=False)

    root = Path(data["image_root"])
    within, bag_vectors = [], []
    for idx in picked:
        key = eligible[int(idx)]
        rows = groups[key][:4]
        vecs = [histogram(root / paths[r]) for r in rows]
        bag_vectors.append(np.mean(vecs, axis=0))
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                within.append(float(vecs[i] @ vecs[j]))

    between = []
    for _ in range(len(within)):
        i, j = rng.integers(0, len(bag_vectors), size=2)
        if i != j:
            between.append(float(bag_vectors[int(i)] @ bag_vectors[int(j)]))

    w = float(np.mean(within)) if within else float("nan")
    b = float(np.mean(between)) if between else float("nan")
    return {
        "records_sampled": int(len(picked)),
        "within_bag_cosine_mean": w,
        "between_bag_cosine_mean": b,
        "ratio_within_over_between": (w / b) if b else None,
        "within_p10_p50_p90": [float(np.percentile(within, q)) for q in (10, 50, 90)] if within else None,
        "note": "颜色直方图（8 bins/channel）余弦，仅作冗余代理；不替代编码器特征",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/dvm_bag.yaml")
    p.add_argument("--mode", choices=("viewpoints", "redundancy", "both"), default="both")
    p.add_argument("--max-records", type=int, default=400, help="冗余统计抽多少条记录")
    p.add_argument("--json", help="把结果写到这个路径")
    a = p.parse_args()

    out = {"config": a.config}
    if a.mode in ("viewpoints", "both"):
        out["viewpoints"] = viewpoint_stats(a.config)
        v = out["viewpoints"]
        print(f"[视角] 记录 {v['records']:,} / 图 {v['images']:,}，均值 {v['images_per_record_mean']:.2f} 张")
        print(f"[视角] 全部同视角的记录占比 {v['share_records_all_same_viewpoint']:.1%}")
        print(f"[视角] 每记录不同视角数 {v['distinct_viewpoints_per_record']}")
        print(f"[视角] 最常见组合 {v['top_combinations'][:3]}")
    if a.mode in ("redundancy", "both"):
        out["redundancy"] = redundancy_stats(a.config, max_records=a.max_records)
        r = out["redundancy"]
        print(f"[冗余] 抽 {r['records_sampled']} 条记录：bag 内 {r['within_bag_cosine_mean']:.3f} "
              f"vs 跨 bag {r['between_bag_cosine_mean']:.3f}（比值 {r['ratio_within_over_between']:.2f}）")

    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"写入 {a.json}")


if __name__ == "__main__":
    main()
