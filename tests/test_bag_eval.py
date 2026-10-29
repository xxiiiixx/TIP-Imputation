"""评测分派：一袋图交给谁、旧单图模型怎么评。

这两个函数是 evaluate.py 与模型之间唯一的胶水，所以单独测：
不需要 torch，用 numpy 数组与假模型就能验真实行为。
"""

import unittest

import numpy as np

from bag_eval import predict_batch, require_sample


class _BagModel:
    """新模型：认一袋图。"""

    def __init__(self):
        self.calls = []

    def predict_bag(self, images, bag, values, missing):
        self.calls.append(("predict_bag", images, bag, values, missing))
        return "cat-bag", "num-bag"

    def __call__(self, image, values, missing):
        self.calls.append(("call", image, values, missing))
        return "cat-row", "num-row"


class _LegacyModel:
    """旧 checkpoint（TIP）：只认单张图。"""

    def __init__(self):
        self.calls = []

    def __call__(self, image, values, missing):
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
    def test_bag_model_sees_the_whole_bag(self):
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

    def test_legacy_model_sees_only_the_first_image(self):
        model, batch = _LegacyModel(), _batch()
        pred = predict_batch(model, batch)

        self.assertEqual(pred, ("cat-row", "num-row"))
        self.assertEqual(len(model.calls), 1)
        kind, image, values, missing = model.calls[0]
        self.assertEqual(kind, "call")
        np.testing.assert_array_equal(image, batch["images"][:, 0])
        self.assertEqual(image.shape, (3, 2))

    def test_legacy_model_works_when_bag_key_is_absent(self):
        model = _LegacyModel()
        batch = _batch()
        batch.pop("bag")

        predict_batch(model, batch)

        self.assertEqual(model.calls[0][1].shape, (3, 2))


class RequireSample(unittest.TestCase):
    def test_bag_model_accepts_any_sample(self):
        for sample in ("all", "first", "random"):
            require_sample(sample, _BagModel())

    def test_legacy_model_requires_first(self):
        require_sample("first", _LegacyModel())

    def test_legacy_model_rejects_all(self):
        with self.assertRaises(ValueError) as ctx:
            require_sample("all", _LegacyModel())
        self.assertIn("sample=first", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
