"""一个数据集、一套样本规则：逐行数据集必须消失，档位与 checkpoint 必须对上。

这些断言一半读源码（守结构），一半调 `bag_eval` 里的纯函数（守语义）——
都不需要 torch，能在本机直接跑。
"""

import unittest
from pathlib import Path

from bag_eval import sample_binding, sample_mode

ROOT = Path(__file__).resolve().parents[1]
DVMDATA = ROOT / "data" / "dvm.py"
TRAIN = ROOT / "train.py"
PROBE = ROOT / "tools" / "probe_modality_gap.py"
EVALUATE = ROOT / "evaluate.py"
BAGDATA = ROOT / "data" / "dvm_bag.py"


class RowDatasetIsGone(unittest.TestCase):
    """一表一图是 bag 的特例，不该再有第二套数据集与 DataModule。"""

    def setUp(self):
        self.src = DVMDATA.read_text(encoding="utf-8")

    def test_no_row_dataset_class(self):
        self.assertNotIn("class DVMDataset", self.src)

    def test_no_row_data_module_class(self):
        self.assertNotIn("class DVMDataModule", self.src)

    def test_helpers_survive(self):
        """删的是类，不是被 bag 依赖的共享函数。"""
        for name in (
            "build_transforms",
            "train_marginals",
            "tabular_inputs",
            "load_image",
            "read_pixels",
            "image_source",
            "evaluation_mask",
            "read_split",
            "load_metadata",
        ):
            self.assertIn(f"def {name}(", self.src)

    def test_no_lightning_import(self):
        """DataModule 搬走后 dvm.py 不再依赖 Lightning。"""
        self.assertNotIn("pytorch_lightning", self.src)


class CallSitesUseTheBagDataset(unittest.TestCase):
    def test_train_always_uses_bag_module(self):
        src = TRAIN.read_text(encoding="utf-8")
        self.assertNotIn("DVMDataModule", src)
        self.assertIn("DVMBagDataModule", src)

    def test_probe_uses_bag_dataset(self):
        src = PROBE.read_text(encoding="utf-8")
        self.assertNotIn("DVMDataset", src)


class SamplePolicy(unittest.TestCase):
    """档位只有三档，拼错必须当场报错，不能静默当成 all。"""

    def test_known_modes_pass(self):
        for mode in ("all", "first", "random"):
            self.assertEqual(sample_mode(mode), mode)

    def test_typo_is_rejected(self):
        with self.assertRaises(ValueError):
            sample_mode("First")

    def test_missing_uses_default(self):
        self.assertEqual(sample_mode(None), "first")

    def test_bag_dataset_validates_at_construction(self):
        """数据集构造时就要走同一套校验，而不是兜底成 all。"""
        src = BAGDATA.read_text(encoding="utf-8")
        self.assertIn('sample_mode(self.d.get("sample"))', src)
        self.assertNotIn('get("sample", "all")', src)


class CheckpointSampleBinding(unittest.TestCase):
    """评测档必须等于 checkpoint 训练时的档，否则两臂不可比且事后无法辨认。"""

    def test_match_is_fine(self):
        self.assertIsNone(sample_binding("all", "all"))

    def test_mismatch_is_an_error(self):
        msg = sample_binding("all", "first")
        self.assertIsNotNone(msg)
        self.assertIn("first", msg)

    def test_unknown_training_mode_is_not_policed(self):
        """059d3ea 之前的 checkpoint 没记这个键，不能因此拒绝加载。"""
        self.assertIsNone(sample_binding(None, "all"))


class EvaluationRecordsWhatItDid(unittest.TestCase):
    def test_no_hardcoded_images_key(self):
        src = EVALUATE.read_text(encoding="utf-8")
        self.assertNotIn('images="bag"', src)

    def test_result_carries_checkpoint_sample(self):
        self.assertIn("checkpoint_sample=", EVALUATE.read_text(encoding="utf-8"))


class UnsupportedImageModeFailsLoudly(unittest.TestCase):
    def test_bag_dataset_rejects_shuffle(self):
        """base.yaml 还列着 shuffle；bag 没实现就不能让它静默变成 normal。"""
        src = BAGDATA.read_text(encoding="utf-8")
        self.assertIn("NotImplementedError", src)


if __name__ == "__main__":
    unittest.main()
