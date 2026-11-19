"""跨字段汇总的三个口径：paper 逐字段 MSE 平均后开方，macro 逐字段 RMSE 平均，micro 按被遮单元池化。"""

import math
import unittest

from eval_metrics import continuous_aggregates


class ContinuousAggregatesTest(unittest.TestCase):
    def test_equal_coverage_macro_and_micro(self):
        out = continuous_aggregates({"num_a": 1.0, "num_b": 0.0}, {"num_a": 3, "num_b": 3})
        self.assertAlmostEqual(out["paper"], math.sqrt(1 / 2), places=9)
        self.assertAlmostEqual(out["macro"], 0.5, places=9)
        self.assertAlmostEqual(out["micro"], math.sqrt(3 / 6), places=9)
        self.assertEqual(out["n"], 6)
        self.assertEqual(out["fields"], 2)

    def test_uneven_coverage_splits_the_two(self):
        out = continuous_aggregates({"num_a": 1.0, "num_b": 0.0}, {"num_a": 1, "num_b": 2})
        self.assertAlmostEqual(out["paper"], math.sqrt(1 / 2), places=9)
        self.assertAlmostEqual(out["macro"], 0.5, places=9)
        self.assertAlmostEqual(out["micro"], math.sqrt(1 / 3), places=9)

    def test_paper_weights_fields_equally(self):
        # 3 个字段的单元数悬殊，paper 仍是各字段 MSE 的等权平均，不受单元数影响。
        out = continuous_aggregates(
            {"num_a": 2.0, "num_b": 0.0, "num_c": 0.0},
            {"num_a": 1, "num_b": 1000, "num_c": 1000},
        )
        self.assertAlmostEqual(out["paper"], math.sqrt(4 / 3), places=9)
        self.assertGreater(out["paper"], out["macro"])

    def test_fields_without_cells_are_dropped(self):
        out = continuous_aggregates({"num_a": 2.0, "num_b": 0.0}, {"num_a": 4, "num_b": 0})
        self.assertAlmostEqual(out["paper"], 2.0, places=9)
        self.assertAlmostEqual(out["macro"], 2.0, places=9)
        self.assertAlmostEqual(out["micro"], 2.0, places=9)
        self.assertEqual(out["fields"], 1)

    def test_empty_is_none(self):
        out = continuous_aggregates({}, {})
        self.assertIsNone(out["paper"])
        self.assertIsNone(out["macro"])
        self.assertIsNone(out["micro"])
        self.assertEqual(out["n"], 0)


if __name__ == "__main__":
    unittest.main()
