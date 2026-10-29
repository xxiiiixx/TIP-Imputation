"""评测口径的回归测试：一袋图怎么装、怎么交给模型、结果里记什么。

全部是行为测试，不需要 torch——用 numpy 数组与假模型就能验真实逻辑。
只有最后两条读源码：它们守的是"不要把那两条路写回来"，行为测不出来。
"""

import unittest
from pathlib import Path

import numpy as np

from tipbag_eval import predict_batch, sample_binding, sample_mode

ROOT = Path(__file__).resolve().parents[1]


class SampleMode(unittest.TestCase):
    def test_three_modes_pass_through(self):
        for name in ("all", "first", "random"):
            self.assertEqual(sample_mode(name), name)

    def test_typo_is_rejected(self):
        """以前写 `d.get("sample", "all")`，拼错会静默变成 all。"""
        with self.assertRaises(ValueError) as ctx:
            sample_mode("First")
        self.assertIn("First", str(ctx.exception))

    def test_missing_key_means_first(self):
        """1:1 产物只有一张图，缺省就是 TIP 口径。"""
        self.assertEqual(sample_mode(None), "first")


class SampleBinding(unittest.TestCase):
    def test_match_is_fine(self):
        self.assertIsNone(sample_binding("all", "all"))

    def test_mismatch_is_only_a_note(self):
        """跨档评测是合法实验（一表一图训练 + 整袋评测），不能拦。"""
        msg = sample_binding("first", "all")
        self.assertIn("训练档 sample=first", msg)
        self.assertIn("本次评测 sample=all", msg)
        self.assertNotIn("不可比。请", msg)

    def test_unknown_training_mode_is_not_policed(self):
        """旧 checkpoint 没记这一档，不能因此拒评。"""
        self.assertIsNone(sample_binding(None, "all"))


class _BagModel:
    def __init__(self):
        self.calls = []

    def predict_bag(self, images, bag, values, missing):
        self.calls.append((images, bag, values, missing))
        return "cat", "num"


class PredictBatch(unittest.TestCase):
    def test_the_whole_bag_goes_in(self):
        model = _BagModel()
        batch = {
            "images": np.zeros((3, 4, 2, 8, 8)),
            "bag": np.ones((3, 4), dtype=bool),
            "input": np.zeros((3, 5)),
            "missing": np.ones((3, 5), dtype=bool),
        }

        self.assertEqual(predict_batch(model, batch), ("cat", "num"))
        self.assertEqual(len(model.calls), 1)
        for got, key in zip(model.calls[0], ("images", "bag", "input", "missing")):
            self.assertIs(got, batch[key])


class Configs(unittest.TestCase):
    def test_base_defaults_to_first(self):
        self.assertRegex(
            (ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"),
            r"(?m)^\s+sample:\s*first\b",
        )

    def test_config_overrides_to_all(self):
        self.assertRegex(
            (ROOT / "configs" / "dvm.yaml").read_text(encoding="utf-8"),
            r"(?m)^\s+sample:\s*all\b",
        )


class RemovedPathsStayRemoved(unittest.TestCase):
    def test_evaluate_has_one_granularity(self):
        src = (ROOT / "evaluate.py").read_text(encoding="utf-8")
        self.assertNotIn("--images", src)
        self.assertNotIn("DVMDataset(", src)
        self.assertIn('sample=cfg["data"]["sample"]', src)

    def test_bag_dataset_fails_loudly(self):
        src = (ROOT / "data" / "tipbag_data.py").read_text(encoding="utf-8")
        self.assertIn("NotImplementedError", src)  # evaluation.image=shuffle
        self.assertIn('raise ValueError("多图产物缺 adv_id 列', src)


if __name__ == "__main__":
    unittest.main()
