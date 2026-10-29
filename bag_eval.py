"""评测分派：一袋图交给谁。

评测只有一种粒度——一条记录一个样本（bag）。装几张图由 `data.sample` 决定：
新模型（带 `predict_bag`）吃整袋；旧 checkpoint 是 TIP，只认单张图，取每袋首图，
这正是官方一图一表的口径，与 `TIP.image` 逐位相同。
"""


def predict_batch(model, batch):
    """bag 批次 → (类别 logits, 数值预测)。

    带 `predict_bag` 的模型看整袋；否则只把每袋首图喂给单图模型。
    """
    if hasattr(model, "predict_bag"):
        return model.predict_bag(
            batch["images"], batch["bag"], batch["input"], batch["missing"]
        )
    return model(batch["images"][:, 0], batch["input"], batch["missing"])


def require_sample(sample, model):
    """单图模型只能配 `sample=first`。

    `sample=all` 时一袋有多张图，单图模型只能看到首图，其余会被静默丢弃——
    那不是官方口径，也不可比，所以在推理前直接报错。
    """
    if hasattr(model, "predict_bag"):
        return
    if sample != "first":
        raise ValueError(
            f"单图 checkpoint 只能用 sample=first 评测（当前 sample={sample}）："
            "它只会看到每袋首图，其余图会被丢弃。"
        )
