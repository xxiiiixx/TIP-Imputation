"""评测分派：一袋图怎么交给模型。

评测只剩一套框架（`TIPBag`），所以这里只有一条路径：整袋进 `predict_bag`。
单图情形是它的特例（bag 里有 1 张），由数据集与模型自己处理，不再有单图分支。
不需要 torch，用 numpy 数组与假模型就能验真实行为。
"""

import unittest

import numpy as np

from bag_eval import predict_batch


class _BagModel:
    """唯一模型：认一袋图。"""

    def __init__(self):
        self.calls = []

    def predict_bag(self, images, bag, values, missing):
        self.calls.append(("predict_bag", images, bag, values, missing))
        return "cat-bag", "num-bag"

    def __call__(self, image, values, missing):
        # 万一有人把单图分支写回来，这条会被记到，测试就失败。
        self.calls.append(("call", image, values, missing))
        return "cat-row", "num-row"


def _batch(n_records=3, n_images=4):
    return {
        "images": np.arange(n_records * n_images * 2, dtype=float).reshape(
            n_records, n_images, 2
        ),
        "bag": np.ones((n_records, n_images), dtype=bool),
        "input": np.zeros((n_records, 5)),
        "missing": np.ones((n_records, 5), dtype=bool),
    }


class PredictBatch(unittest.TestCase):
    def test_the_whole_bag_goes_in(self):
        model, batch = _BagModel(), _batch()
        pred = predict_batch(model, batch)

        self.assertEqual(pred, ("cat-bag", "num-bag"))
        self.assertEqual(len(model.calls), 1)
        kind, images, bag, values, missing = model.calls[0]
        self.assertEqual(kind, "predict_bag")
        self.assertIs(images, batch["images"])
        self.assertIs(bag, batch["bag"])
        self.assertIs(values, batch["input"])
        self.assertIs(missing, batch["missing"])

    def test_single_image_bag_is_the_same_call(self):
        """一袋一张图时走同一条路径：形状 (B,1,·) 原样传下去。"""
        model, batch = _BagModel(), _batch(n_images=1)
        predict_batch(model, batch)

        kind, images = model.calls[0][:2]
        self.assertEqual(kind, "predict_bag")
        self.assertEqual(images.shape, (3, 1, 2))

    def test_there_is_no_single_image_branch_left(self):
        from pathlib import Path

        src = (Path(__file__).resolve().parents[1] / "bag_eval.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn('hasattr(model, "predict_bag")', src)
        self.assertNotIn("images`[:, 0]", src.replace('"', "`"))


if __name__ == "__main__":
    unittest.main()
