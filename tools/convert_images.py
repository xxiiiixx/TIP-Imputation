"""按已保存的 manifest 将 JPG 转为逐图 uint8 RGB .npy；供 notebook/命令行复用。"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def convert_images(prepared, image_root):
    """读取三个 split 的 image_npy 索引，返回新转换/已有文件数量。

    输入 JPG 与输出 .npy 同目录同名，不重复 resize、不缓存 ResNet 特征。
    已有 .npy 不覆盖，但仍检查 dtype/shape；完整对齐由 inspect_data 检查。
    """
    created, existing = 0, 0
    for split in ["train", "val", "test"]:
        manifest = pd.read_csv(Path(prepared) / f"{split}_manifest.csv")
        for relative in manifest.image_npy:
            dest = Path(image_root) / relative
            if dest.exists():
                pixels = np.load(dest, mmap_mode="r", allow_pickle=False)
                existing += 1
            else:
                with Image.open(dest.with_suffix(".jpg")) as image:
                    pixels = np.asarray(image.convert("RGB"))
                np.save(dest, pixels, allow_pickle=False)
                created += 1
            if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[-1] != 3:
                raise ValueError(
                    f"{dest}: expected uint8 HWC RGB, got {pixels.shape}, {pixels.dtype}"
                )
    return {"created": created, "existing": existing}


def main():
    """例：--prepared datasets/dvm_prepared --image-root datasets/DVM/resized_DVM。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--image-root", required=True)
    args = parser.parse_args()
    print(convert_images(args.prepared, args.image_root))


if __name__ == "__main__":
    main()
