"""训练前检查所有图像的格式与跨 split 样本对齐（.npy 或 .jpg，按 data.image_format 解析）。"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from common import read_config
from data.dvm import image_source, read_pixels, read_split, load_metadata


def inspect_data(c):
    """配置字典 → 检查报告；读取所有图像头，不把全图像集载入内存。

    检查字段数/类别范围、ID 与路径不重复、uint8 [H,W,3]；报告少量样本范围。
    返回报告供 notebook 展示，保存动作留给调用端。
    """
    meta = load_metadata(c["data"]["root"])
    report, seen_ids, seen_paths = {"protocol": meta["protocol"], "splits": {}}, set(), set()
    for split in ["train", "val", "test"]:
        x, observed, manifest = read_split(c["data"]["root"], split)
        assert x.shape[1] == len(meta["categorical"]) + len(meta["numerical"])
        for j, k in enumerate(meta["cardinalities"]):
            v = x[observed[:, j], j]
            assert ((v >= 0) & (v < k) & (v == np.floor(v))).all()
        ids, paths = set(manifest.sample_id), set(manifest.image_npy)
        assert seen_ids.isdisjoint(ids) and seen_paths.isdisjoint(paths), "Cross-split overlap"
        assert len(paths) == len(manifest), "Repeated image within split"
        seen_ids |= ids
        seen_paths |= paths
        examples, shapes = [], {}
        for i, row in manifest.iterrows():
            path = image_source(c["data"], row.image_npy)
            if path.suffix == ".npy":
                im = np.load(path, mmap_mode="r", allow_pickle=False)
            else:
                im = read_pixels(path)
            assert im.dtype == np.uint8 and im.ndim == 3 and im.shape[2] == 3, (
                f"Unsupported image {path}: {im.shape} {im.dtype}"
            )
            shapes[str(im.shape)] = shapes.get(str(im.shape), 0) + 1
            if i < 5:
                examples.append(
                    {
                        "index": i,
                        "sample_id": row.sample_id,
                        "file": row.image_npy,
                        "shape": list(im.shape),
                        "dtype": str(im.dtype),
                        "min": int(im.min()),
                        "max": int(im.max()),
                    }
                )
        manifest_bytes = (Path(c["data"]["root"]) / f"{split}_manifest.csv").read_bytes()
        report["splits"][split] = {
            "rows": len(x),
            "observed_per_field": observed.sum(0).tolist(),
            "shapes": shapes,
            "examples": examples,
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        }
    return report


def main():
    """读取 YAML；检查通过后在准备目录保存 inspection.json。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dvm.yaml")
    args = parser.parse_args()
    cfg = read_config(args.config)
    report = inspect_data(cfg)
    output = Path(cfg["data"]["root"]) / "inspection.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

