"""多图（P1）数据集自检：每记录图像数、split 泄漏、图像文件、组批内正样本对数。

只读已导出的 prepared 目录（`configs/dvm_multi.yaml` 的 `data.root`），不改任何文件。
在服务器上先跑 `prepare.py`，再跑本脚本，确认 P1 的前提成立后再开训练。

用法：
    python tools/check_multi_prepared.py --root /backup01/caiwang/DVM/dvm_multi_v1
    python tools/check_multi_prepared.py --root ... --batch-size 256 --check-images 50 --json out.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def load_manifest(root, split):
    """读取一个 split 的 manifest，并确认它带 adv_id（多图数据集才有）。"""
    path = Path(root) / f"{split}_manifest.csv"
    if not path.exists():
        raise SystemExit(f"缺少 {path}；先跑 prepare.py --config configs/dvm_multi.yaml")
    manifest = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "adv_id" not in manifest.columns:
        raise SystemExit(f"{path} 没有 adv_id 列，这不是多图数据集（prepare.multi_image 需为 true）")
    return manifest


def per_record_stats(adv_ids):
    """按记录统计图像数分布。"""
    counts = pd.Series(Counter(adv_ids))
    return {
        "rows": int(len(adv_ids)),
        "records": int(counts.size),
        "images_per_record_mean": round(float(counts.mean()), 3),
        "median": int(counts.median()),
        "p90": int(counts.quantile(0.9)),
        "p99": int(counts.quantile(0.99)),
        "max": int(counts.max()),
        "ge2_ratio": round(float((counts >= 2).mean()), 4),
    }


def batch_stats(adv_ids, batch_size, seed=2022):
    """模拟 GroupBatchSampler 的贪心组批，统计批数与批内同组正样本占比。"""
    groups = {}
    for i, a in enumerate(adv_ids):
        groups.setdefault(a, []).append(i)
    keys = np.asarray(sorted(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    batches, batch, size = [], [], 0
    for k in keys:
        idx = groups[k]
        if batch and size + len(idx) > batch_size:
            batches.append(batch)
            batch, size = [], 0
        batch.extend(idx)
        size += len(idx)
    if batch:
        batches.append(batch)
    same, total = 0, 0
    for b in batches:
        c = Counter(adv_ids[i] for i in b)
        same += sum(n * (n - 1) // 2 for n in c.values())
        total += len(b) * (len(b) - 1) // 2
    sizes = [len(b) for b in batches]
    return {
        "batches": len(batches),
        "batch_size_mean": round(float(np.mean(sizes)), 2),
        "batch_size_min": int(np.min(sizes)),
        "records_per_batch_mean": round(len(adv_ids) / len(batches) / (len(adv_ids) / len({*adv_ids})), 2),
        "same_group_positive_pairs_per_batch": round(same / len(batches), 2),
        "same_group_pair_ratio": round(same / total, 5) if total else 0.0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="prepared 数据根目录（configs 里的 data.root）")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--check-images", type=int, default=20, help="每个 split 抽查多少张图是否存在")
    p.add_argument("--image-root", default=None, help="图像根目录；缺省用 metadata.json 里的 image_root")
    p.add_argument("--json", default=None)
    args = p.parse_args()

    root = Path(args.root)
    meta = {}
    if (root / "metadata.json").exists():
        meta = json.loads((root / "metadata.json").read_text())
    image_root = Path(args.image_root or meta.get("image_root") or "")

    report = {"root": str(root), "protocol": meta.get("protocol"), "multi_image": meta.get("multi_image")}
    manifests = {s: load_manifest(root, s) for s in ("train", "val", "test")}

    for split, m in manifests.items():
        stats = per_record_stats(m["adv_id"].tolist())
        report[split] = stats
        print(f"[{split}] 行 {stats['rows']} / 记录 {stats['records']} / "
              f"每记录 {stats['images_per_record_mean']} 张（中位 {stats['median']}，p90 {stats['p90']}，"
              f"最大 {stats['max']}）/ ≥2 张占比 {stats['ge2_ratio']:.1%}")

    # 跨 split 记录泄漏：多图模式下同一记录的图分到两个 split 会直接虚高验证集。
    sets = {s: set(m["adv_id"]) for s, m in manifests.items()}
    leaks = {
        f"{a}-{b}": len(sets[a] & sets[b])
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    report["record_leaks"] = leaks
    print(f"[泄漏] 跨 split 相同记录数 {leaks}（必须全为 0）")

    # 抽查图像文件：manifest 里的 image_npy 是相对 image_root 的路径。
    if args.check_images > 0 and image_root and str(image_root) != ".":
        missing = []
        for split, m in manifests.items():
            for rel in m["image_npy"].head(args.check_images):
                if not (image_root / rel).exists():
                    missing.append(str(image_root / rel))
        report["missing_images"] = missing[:20]
        report["missing_image_count"] = len(missing)
        print(f"[图像] 抽查 {args.check_images}/split，缺失 {len(missing)} 个"
              + (f"，例如 {missing[0]}" if missing else ""))

    b = batch_stats(manifests["train"]["adv_id"].tolist(), args.batch_size)
    report["batches"] = b
    print(f"[组批] batch {args.batch_size}：{b['batches']} 批/轮，平均 {b['batch_size_mean']} 行"
          f"（最小 {b['batch_size_min']}），批内同组正样本对 {b['same_group_positive_pairs_per_batch']} 对"
          f"（占全部行对 {b['same_group_pair_ratio']:.2%}）")

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"[写出] {args.json}")


if __name__ == "__main__":
    main()
