"""评测粒度只剩 bag：row 入口必须从 evaluate.py 里消失。

这些断言直接读源码，因为它们要守的是 CLI 表面与数据入口，
而不是某个函数的返回值——跑起来不需要 torch。
"""

import unittest
from pathlib import Path

EVALUATE = Path(__file__).resolve().parents[1] / "evaluate.py"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class RowPathRemoved(unittest.TestCase):
    def setUp(self):
        self.src = EVALUATE.read_text(encoding="utf-8")

    def test_no_images_flag(self):
        """--images 分成 row/bag 两档，就是 61,400 行的来源；它必须消失。"""
        self.assertNotIn("--images", self.src)

    def test_no_row_dataset_construction(self):
        """评测不再构造逐行数据集，只走 DVMBagDataset。"""
        self.assertNotIn("DVMDataset(", self.src)

    def test_result_reports_sample_not_images(self):
        """结果里记的是 sample（装几张图），不是一个叫 images 的粒度开关。"""
        self.assertNotIn("images=images", self.src)
        self.assertIn("sample=cfg[\"data\"][\"sample\"]", self.src)


class SampleHasADefault(unittest.TestCase):
    """每份配置都必须解析出 data.sample，否则评测读它时 KeyError。"""

    def test_base_declares_sample(self):
        """base.yaml 给缺省值 first：1:1 产物只有一张图，first 就是 TIP 口径。"""
        self.assertRegex(
            (CONFIGS / "base.yaml").read_text(encoding="utf-8"),
            r"(?m)^\s+sample:\s*first\b",
        )

    def test_bag_overrides_sample(self):
        """bag 配置覆盖成 all，否则 S3 的 all 档在评测时会被截成首图。"""
        self.assertRegex(
            (CONFIGS / "dvm_bag.yaml").read_text(encoding="utf-8"),
            r"(?m)^\s+sample:\s*all\b",
        )


if __name__ == "__main__":
    unittest.main()
