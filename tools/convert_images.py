"""按已保存的 manifest 将 JPG 转为逐图 uint8 RGB .npy；供 notebook/命令行复用。

只转 manifest 引用到的图，不扫全库；已存在的 .npy 跳过但仍校验 dtype/shape，
所以中断后重跑会接着做。

用法（仓库根目录，转 bag 产物用到的全部图）：

    python tools/convert_images.py --config configs/dvm_bag.yaml --workers 8

先小样本试一下能不能找到 jpg：

    python tools/convert_images.py --config configs/dvm_bag.yaml --limit 200
"""

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_config  # noqa: E402

SPLITS = ("train", "val", "test")


def _check(path):
    pixels = np.load(path, mmap_mode="r", allow_pickle=False)
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
        raise ValueError(f"{path}: expected uint8 HWC RGB, got {pixels.shape}, {pixels.dtype}")


def _convert_one(task):
    """单张图：已存在则校验，否则读 jpg 写成 npy。返回 (状态, 相对路径)（子进程里跑）。"""
    image_root, relative = task
    dest = Path(image_root) / relative
    if dest.exists():
        _check(dest)
        return "existing", relative
    source = dest.with_suffix(".jpg")
    if not source.exists():
        return "missing_jpg", relative
    with Image.open(source) as image:
        pixels = np.asarray(image.convert("RGB"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.save(dest, pixels, allow_pickle=False)
    return "created", relative


def collect(prepared, splits=SPLITS):
    """三个 split 的 image_npy 去重后的相对路径，保持出现顺序。"""
    out = {}
    for split in splits:
        manifest = pd.read_csv(Path(prepared) / f"{split}_manifest.csv")
        for relative in manifest.image_npy:
            out.setdefault(relative, None)
    return list(out)


def convert_images(prepared, image_root, splits=SPLITS, workers=1, limit=None, log_every=5000):
    relatives = collect(prepared, splits)
    if limit:
        relatives = relatives[:limit]
    tasks = [(str(image_root), r) for r in relatives]
    total = len(tasks)
    counts = {"created": 0, "existing": 0, "missing_jpg": 0}
    missing_examples = []
    started = time.time()

    def record(status, relative):
        counts[status] = counts.get(status, 0) + 1
        if status == "missing_jpg" and len(missing_examples) < 3:
            missing_examples.append(str(Path(image_root) / relative))
        done = sum(counts.values())
        if log_every and done % log_every == 0:
            rate = done / max(time.time() - started, 1e-9)
            eta = (total - done) / rate if rate else float("inf")
            print(f"[{done}/{total}] {rate:.0f} img/s  ETA {eta / 60:.1f} min  {counts}", flush=True)

    if workers <= 1:
        for task in tasks:
            status, relative = _convert_one(task)
            record(status, relative)
    else:
        with Pool(workers) as pool:
            for status, relative in pool.imap_unordered(_convert_one, tasks, chunksize=64):
                record(status, relative)

    return {
        "total": total,
        "created": counts["created"],
        "existing": counts["existing"],
        "missing_jpg": counts["missing_jpg"],
        "missing_examples": missing_examples,
        "seconds": round(time.time() - started, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/dvm.yaml")
    parser.add_argument("--splits", default=",".join(SPLITS), help="要转的 split，逗号分隔")
    parser.add_argument("--workers", type=int, default=1, help="并行进程数；1 为串行")
    parser.add_argument("--limit", type=int, help="只转前 N 张（试跑用）")
    args = parser.parse_args()

    cfg = read_config(args.config)
    result = convert_images(
        cfg["data"]["root"], cfg["data"]["image_root"],
        splits=tuple(s for s in args.splits.split(",") if s),
        workers=args.workers, limit=args.limit,
    )
    print(result)
    if result["missing_jpg"]:
        print(f"注意：{result['missing_jpg']} 张找不到对应 jpg，例如 {result['missing_examples']}")


if __name__ == "__main__":
    main()
