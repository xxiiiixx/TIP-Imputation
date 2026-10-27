"""S1 诊断：视角结构与 bag 内图像冗余。

只读，不改任何数据。回答三个问题：

1. **可用的**视角结构是什么？`Predicted_viewpoint` 在筛选后的记录里怎么分布，
   一条记录总共有几张图（pool 口径，来自 Image_table）。
2. **实际进训练的** bag 里视角是否真的不同？同一记录的 ≤k_max 张图若大多是同一
   视角，多图就没有"视角互补"可言，H1 直接死（bag 口径，来自 manifest）。
3. bag 内的图像彼此有多像？用颜色直方图余弦做代理（不需要模型）：若 bag 内的相似度
   明显高于跨 bag（比值远大于 1），说明"多图"多半是重复证据，均值池化只是多算几遍；
   若两者接近 1，说明 bag 内的图确实彼此不同。

pool 与 bag 必须分开报：前者说数据里有几张，后者说模型实际看到几张。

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
from PIL import Image
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import read_config  # noqa: E402

IMAGE_TABLE = "Image_table.csv"
TABLES_DIR = "tables_V2.0"
BINS = 8
SPLITS = ("train", "val", "test")


def read_image_table(raw_root):
    """直接读原始 Image_table（不 import prepare：那条链会连带拉进 torch/sklearn）。

    目录布局与 `prepare.read_tables` 一致：`<raw_root>/tables_V2.0/Image_table.csv`，
    同时兼容直接放在 raw_root 下的老布局。
    """
    base = Path(raw_root)
    candidates = (base / TABLES_DIR / IMAGE_TABLE, base / IMAGE_TABLE)
    for path in candidates:
        if path.exists():
            frame = pd.read_csv(path)
            frame.columns = frame.columns.str.strip()
            frame["Adv_ID"] = (
                frame["Image_ID"].astype(str).str.split("$$", regex=False).str[:2].str.join("$$")
            )
            return frame
    raise SystemExit(
        f"找不到 {IMAGE_TABLE}，试过：" + "、".join(str(p) for p in candidates)
    )


def read_manifest(root, split):
    """只读 manifest（不需要 torch：data.dvm 会连带导入 torch，这里不碰它）。"""
    return pd.read_csv(Path(root) / f"{split}_manifest.csv", dtype=str, keep_default_na=False)


def image_name_of(npy_path):
    """manifest 的 image_npy 以 Image_name 为文件名，去掉 .npy 还原（兜底用）。"""
    return Path(str(npy_path)).name[:-4]


def image_name_from_sample_id(sample_id, adv_id):
    """sample_id = Adv_ID$$Image_name，减掉 Adv_ID 前缀就是 Image_name 原值。

    比从 npy 路径反推可靠：Image_name 里带扩展名或带点号时，路径反推会被
    `with_suffix(".npy")` 改掉，名字就对不上了。
    """
    prefix = adv_id + "$$"
    text = str(sample_id)
    return text[len(prefix):] if text.startswith(prefix) else None


def record_stats(frame, key="Adv_ID", value="view"):
    """按记录聚合视角：每记录的不同视角数、是否全部同视角、最常见组合。"""
    filled = frame[value].fillna("<空>").astype(str)
    frame = frame.assign(view=filled)
    per_record = frame.groupby(key)["view"].apply(lambda s: tuple(sorted(s)))
    n_distinct = per_record.apply(lambda t: len(set(t)))
    n_images = per_record.apply(len)
    combos = Counter(per_record.tolist())
    total = len(per_record)
    return {
        "records": int(total),
        "images": int(len(frame)),
        "images_per_record_mean": float(n_images.mean()) if total else None,
        "images_per_record_p50_p90_p99": (
            [float(x) for x in np.percentile(n_images, [50, 90, 99])] if total else None
        ),
        "viewpoint_marginal_top": Counter(filled.tolist()).most_common(12),
        "distinct_viewpoints_per_record": {
            str(k): int(v) for k, v in n_distinct.value_counts().sort_index().items()
        },
        "share_records_single_image": float((n_images == 1).mean()) if total else None,
        "share_records_all_same_viewpoint": float(
            (n_distinct[n_images > 1] == 1).mean()
        ) if total and (n_images > 1).any() else None,
        "top_combinations": [
            {"combination": list(c), "records": n} for c, n in combos.most_common(10)
        ],
        "empty_viewpoint_share": float((filled == "<空>").mean()) if len(filled) else None,
    }


def pool_viewpoints(cfg):
    """pool 口径：筛选后记录在 Image_table 里的全部图像。"""
    images = read_image_table(cfg["prepare"]["raw_root"])
    keep = surviving_ids(cfg["data"]["root"])
    sub = images[images["Adv_ID"].isin(keep)]
    out = record_stats(sub, key="Adv_ID", value="Predicted_viewpoint")
    out["note"] = "pool：这些记录在 Image_table 里总共有的图，不含 k_max 抽样"
    return out


def bag_viewpoints(cfg):
    """bag 口径：manifest 里实际进训练的 ≤k_max 行，逐行匹配视角。"""
    images = read_image_table(cfg["prepare"]["raw_root"])
    name = images["Image_name"].astype(str)
    conflicts = int((images.groupby(name)["Predicted_viewpoint"].nunique() > 1).sum())
    mapping = pd.Series(images["Predicted_viewpoint"].values, index=name.values)

    frames = []
    for split in SPLITS:
        manifest = read_manifest(cfg["data"]["root"], split)
        if "adv_id" not in manifest.columns:
            raise SystemExit("bag 口径需要 bag 产物（manifest 里有 adv_id 列）")
        adv = manifest["adv_id"].astype(str)
        sid = manifest["sample_id"].astype(str)
        derived = pd.Series(
            [image_name_from_sample_id(s, a) for s, a in zip(sid, adv)],
            index=manifest.index, dtype="object",
        )
        npy_name = manifest["image_npy"].map(image_name_of)
        # 依次回退：sample_id 反推 → npy 文件名 → 去掉最后一个点号后缀
        name = derived.where(derived.isin(mapping.index), npy_name)
        name = name.where(name.isin(mapping.index), npy_name.str.rsplit(".", n=1).str[0])
        part = pd.DataFrame({"Adv_ID": adv, "Image_name": name, "split": split})
        part["view"] = part["Image_name"].map(mapping)
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True)

    out = record_stats(frame, key="Adv_ID", value="view")
    out["records_by_split"] = {s: int((f["Adv_ID"].nunique())) for s, f in zip(SPLITS, frames)}
    out["rows_by_split"] = {s: int(len(f)) for s, f in zip(SPLITS, frames)}
    # 两种"没有视角"要分开：名字在 Image_table 里但没标注，和名字根本匹配不上。
    matched = frame["Image_name"].isin(mapping.index)
    out["unmatched_images"] = int((~matched).sum())
    out["matched_but_empty_viewpoint"] = int((matched & frame["view"].isna()).sum())
    # 空视角占比只在"匹配上"的行里算，否则匹配失败会伪装成"没标注"。
    out["empty_viewpoint_share"] = float(frame.loc[matched, "view"].isna().mean()) if matched.any() else None
    out["image_name_conflicts"] = conflicts
    out["note"] = "bag：manifest 里实际进训练的图，按 adv_id 聚合"
    return out


def surviving_ids(root, splits=SPLITS):
    """预处理产物里真正留下来的 Adv_ID（最终样本集，不是 Image_table 全集）。"""
    ids = set()
    for split in splits:
        manifest = read_manifest(root, split)
        if "adv_id" in manifest.columns:
            ids.update(manifest["adv_id"].astype(str))
        else:  # 1:1 产物没有 adv_id 列，用 sample_id 的前两段还原
            ids.update(manifest["sample_id"].astype(str).str.split("$$").str[:2].str.join("$$"))
    return ids


def pixels(path):
    """读 uint8 HWC RGB：优先 .npy，不存在或半截就退回同名 .jpg。"""
    path = Path(path)
    if path.suffix == ".npy":
        try:
            return np.load(path, allow_pickle=False)
        except (OSError, ValueError):
            pass
    jpeg = path.with_suffix(".jpg")
    if jpeg.exists():
        with Image.open(jpeg) as handle:
            return np.asarray(handle.convert("RGB"))
    raise FileNotFoundError(str(path))


def histogram(path, bins=BINS):
    arr = pixels(path)
    flat = arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr.reshape(-1, 1)
    out = []
    for c in range(min(3, flat.shape[1])):
        h, _ = np.histogram(flat[:, c], bins=bins, range=(0, 255))
        out.append(h)
    vec = np.concatenate(out).astype(np.float64)
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def redundancy_stats(cfg, max_records=400, seed=2022):
    """bag 内两两余弦 vs 不同 bag 均值向量之间的余弦。"""
    manifest = read_manifest(cfg["data"]["root"], "train")
    if "adv_id" not in manifest.columns:
        raise SystemExit("冗余统计需要 bag 产物（manifest 里有 adv_id 列）")
    adv = manifest["adv_id"].astype(str).tolist()
    paths = manifest["image_npy"].tolist()
    groups = {}
    for row, key in enumerate(adv):
        groups.setdefault(key, []).append(row)
    eligible = [k for k, v in groups.items() if len(v) >= 2]
    rng = np.random.default_rng(seed)
    n_pick = min(max_records, len(eligible))
    picked = rng.choice(len(eligible), size=n_pick, replace=False)

    root = Path(cfg["data"]["image_root"])
    within, bag_vectors, skipped = [], [], 0
    for idx in picked:
        rows = groups[eligible[int(idx)]][:4]
        try:
            vecs = [histogram(root / paths[r]) for r in rows]
        except FileNotFoundError:
            skipped += 1
            continue
        bag_vectors.append(np.mean(vecs, axis=0))
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                within.append(float(vecs[i] @ vecs[j]))

    between = []
    if len(bag_vectors) >= 2:
        for _ in range(len(within) or 1):
            i, j = rng.choice(len(bag_vectors), size=2, replace=False)
            between.append(float(bag_vectors[int(i)] @ bag_vectors[int(j)]))

    w = float(np.mean(within)) if within else float("nan")
    b = float(np.mean(between)) if between else float("nan")
    return {
        "records_sampled": int(len(bag_vectors)),
        "records_skipped_missing_image": int(skipped),
        "within_bag_cosine_mean": w,
        "between_bag_cosine_mean": b,
        "ratio_within_over_between": (w / b) if b else None,
        "within_p10_p50_p90": (
            [float(np.percentile(within, q)) for q in (10, 50, 90)] if within else None
        ),
        "note": "颜色直方图（8 bins/channel）余弦，仅作冗余代理；不替代编码器特征",
    }


def _bags(manifest, seed, max_records, min_images=2):
    """按 adv_id 分组，抽至多 max_records 条记录，每条最多取 4 张图的 manifest 行号。"""
    if "adv_id" not in manifest.columns:
        raise SystemExit("该统计需要 bag 产物（manifest 里有 adv_id 列）")
    adv = manifest["adv_id"].astype(str).tolist()
    groups = {}
    for row, key in enumerate(adv):
        groups.setdefault(key, []).append(row)
    eligible = [k for k, v in groups.items() if len(v) >= min_images]
    rng = np.random.default_rng(seed)
    n_pick = min(max_records, len(eligible))
    picked = rng.choice(len(eligible), size=n_pick, replace=False)
    return [groups[eligible[int(i)]][:4] for i in picked]


def embedding_redundancy(cfg, checkpoint, max_records=400, seed=2022, batch=16, split="train"):
    """用预训练图像编码器替代颜色直方图：bag 内 / 跨 bag 余弦。

    分两个空间报：projector 输出（ITC 实际度量相似度的空间）与 ResNet 池化特征。
    split 默认为 train（该 split 的首图在 1:1 预训练里被见过，within 会被抬高）；
    要判断"没见过的记录是否也这么接近"，传 test。
    """
    import torch
    from common import make_model
    from data.dvm import build_transforms, image_source, load_metadata, read_pixels

    d = cfg["data"]
    meta = load_metadata(d["root"])
    model = make_model(cfg, meta)
    state = torch.load(checkpoint, map_location="cpu")
    state = state.get("state_dict", state) if isinstance(state, dict) else state
    stripped = {k[len("model."):]: v for k, v in state.items() if str(k).startswith("model.")}
    missing, unexpected = model.load_state_dict(stripped or state, strict=False)
    if len(missing) or len(unexpected):
        raise SystemExit(
            f"checkpoint 与模型结构不匹配，特征不可信：缺 {len(missing)} 个键"
            f"（如 {list(missing)[:3]}），多 {len(unexpected)} 个键（如 {list(unexpected)[:3]}）"
        )
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    _, resize = build_transforms(d)
    manifest = read_manifest(d["root"], split)
    groups = _bags(manifest, seed, max_records)

    def embed(rows):
        tensors = []
        for r in rows:
            pixels_ = read_pixels(image_source(d, manifest.image_npy.iloc[r]))
            resized = resize(image=pixels_)["image"]
            tensors.append(torch.from_numpy(resized.copy()).permute(2, 0, 1).float() / 255)
        with torch.no_grad():
            z, f = model.image(torch.stack(tensors).to(device))
            z = torch.nn.functional.normalize(z, dim=1)
            pooled = torch.nn.functional.normalize(f.mean((2, 3)), dim=1)
        return z.cpu().numpy(), pooled.cpu().numpy()

    out, dims = {}, {}
    for space in ("projection", "pooled"):
        within, bags, skipped = [], [], 0
        for rows in groups:
            try:
                z, pooled = embed(rows)
            except FileNotFoundError:
                skipped += 1
                continue
            vecs = z if space == "projection" else pooled
            dims.setdefault(space, int(vecs.shape[1]))
            bags.append(vecs.mean(axis=0))
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    within.append(float(vecs[i] @ vecs[j]))
        between = []
        if len(bags) >= 2:
            rng = np.random.default_rng(seed)
            for _ in range(max(len(within), 1)):
                i, j = rng.choice(len(bags), size=2, replace=False)
                between.append(float(bags[int(i)] @ bags[int(j)]))
        w = float(np.mean(within)) if within else float("nan")
        b = float(np.mean(between)) if between else float("nan")
        out[space] = {
            "records_sampled": len(bags),
            "within_bag_cosine_mean": w,
            "between_bag_cosine_mean": b,
            "ratio_within_over_between": (w / b) if b else None,
            "within_p10_p50_p90": [float(np.percentile(within, q)) for q in (10, 50, 90)] if within else None,
            "dim": dims.get(space),
        }
        skipped_total = skipped
    out["records_skipped_missing_image"] = skipped_total
    out["checkpoint"] = str(checkpoint)
    out["split"] = split
    out["note"] = "编码器特征余弦；两个空间分别报，不混用"
    return out


def image_root_stats(cfg, sample=200, seed=2022):
    """manifest 里的图在 image_root 下能不能读到——分别数 .npy 与 .jpg。"""
    manifest = read_manifest(cfg["data"]["root"], "train")
    root = Path(cfg["data"]["image_root"])
    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(len(manifest), size=min(sample, len(manifest)), replace=False))
    rows = manifest.iloc[picks]
    has_npy = [(root / p).exists() for p in rows["image_npy"]]
    has_jpg = [(root / p).with_suffix(".jpg").exists() for p in rows["image_npy"]]
    readable = [n or j for n, j in zip(has_npy, has_jpg)]
    examples = [
        {"sample_id": str(r["sample_id"]), "image_npy": str(r["image_npy"]),
         "npy": bool(n), "jpg": bool(j), "readable": bool(n or j)}
        for (_, r), n, j in zip(rows.head(3).iterrows(), has_npy[:3], has_jpg[:3])
    ]
    return {
        "image_root": str(root),
        "rows_checked": int(len(rows)),
        "share_npy": float(np.mean(has_npy)) if has_npy else None,
        "share_jpg": float(np.mean(has_jpg)) if has_jpg else None,
        "share_readable": float(np.mean(readable)) if readable else None,
        "examples": examples,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/dvm_bag.yaml")
    p.add_argument("--mode", choices=("viewpoints", "redundancy", "embedding", "both"), default="both")
    p.add_argument("--max-records", type=int, default=400, help="冗余统计抽多少条记录")
    p.add_argument("--checkpoint", help="--mode embedding 需要：预训练权重，用它抽图像特征")
    p.add_argument("--split", default="train", choices=("train", "val", "test"),
                   help="--mode embedding 抽哪个 split 的记录；test 才是预训练没见过的记录")
    p.add_argument("--json", help="把结果写到这个路径")
    a = p.parse_args()

    out = {"config": a.config}
    if a.mode in ("viewpoints", "both"):
        out["pool"] = pool_viewpoints(read_config(a.config))
        out["bag"] = bag_viewpoints(read_config(a.config))
        for label in ("pool", "bag"):
            v = out[label]
            print(f"[{label}] 记录 {v['records']:,} / 图 {v['images']:,}，"
                  f"均值 {v['images_per_record_mean']:.2f} 张")
            print(f"[{label}] 单图记录 {v['share_records_single_image']:.1%}，"
                  f"多图记录里全部同视角 {v['share_records_all_same_viewpoint']:.1%}")
            print(f"[{label}] 每记录不同视角数 {v['distinct_viewpoints_per_record']}")
            print(f"[{label}] 最常见组合 {v['top_combinations'][:3]}")
        print(f"[bag] 匹配不到 Image_table 的图 {out['bag']['unmatched_images']}，"
              f"匹配上但视角为空 {out['bag']['matched_but_empty_viewpoint']}，"
              f"同名图视角冲突 {out['bag']['image_name_conflicts']}")
    if a.mode in ("redundancy", "both"):
        cfg = read_config(a.config)
        out["images_on_disk"] = image_root_stats(cfg)
        d = out["images_on_disk"]
        print(f"[磁盘] {d['rows_checked']} 行抽样：.npy {d['share_npy']:.1%}、"
              f".jpg {d['share_jpg']:.1%}、可读 {d['share_readable']:.1%}（{d['image_root']}）")
        if d["share_readable"] < 0.99:
            for e in d["examples"]:
                print(f"[磁盘] 例：{e['image_npy']} npy={e['npy']} jpg={e['jpg']}")
        out["redundancy"] = redundancy_stats(cfg, max_records=a.max_records)
        r = out["redundancy"]
        print(f"[冗余] 抽 {r['records_sampled']} 条记录：bag 内 {r['within_bag_cosine_mean']:.3f} "
              f"vs 跨 bag {r['between_bag_cosine_mean']:.3f}（比值 {r['ratio_within_over_between']:.2f}）")
        if r["records_skipped_missing_image"]:
            print(f"[冗余] 跳过 {r['records_skipped_missing_image']} 条（图读不到）")

    if a.mode == "embedding":
        if not a.checkpoint:
            raise SystemExit("--mode embedding 需要 --checkpoint <best.ckpt>")
        cfg = read_config(a.config)
        e = embedding_redundancy(cfg, a.checkpoint, max_records=a.max_records, split=a.split)
        out["embedding"] = e
        for space in ("projection", "pooled"):
            s = e[space]
            print(f"[特征/{space} {s['dim']}d] bag 内 {s['within_bag_cosine_mean']:.3f} vs "
                  f"跨 bag {s['between_bag_cosine_mean']:.3f}（比值 {s['ratio_within_over_between']:.2f}）"
                  f"  记录 {s['records_sampled']}（{e['split']}）")
        if e["records_skipped_missing_image"]:
            print(f"[特征] 跳过 {e['records_skipped_missing_image']} 条（图读不到）")

    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"写入 {a.json}")


if __name__ == "__main__":
    main()
