"""按已保存的 manifest 将 JPG 转为逐图 uint8 RGB .npy；供 notebook/命令行复用。"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_config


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
    """从统一 YAML 读取表格目录和图像目录。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dvm.yaml")
    args = parser.parse_args()
    cfg = read_config(args.config)
    print(convert_images(cfg["data"]["root"], cfg["data"]["image_root"]))


if __name__ == "__main__":
    main()

