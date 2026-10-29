"""评测分派：一袋图交给谁。

评测只有一种粒度——一条记录一个样本（bag）。装几张图由 `data.sample` 决定：
新模型（带 `predict_bag`）吃整袋；旧 checkpoint 是 TIP，只认单张图，取每袋首图，
这正是官方一图一表的口径。注意"逐位相同"只在同一个预处理产物内成立：
mask 是在该产物的行池里抽的，1:1 产物与多图产物的行池不同，遮的格子也不同。
"""

SAMPLE_MODES = ("all", "first", "random")


def sample_mode(name):
    """把 `data.sample` 规范成三档之一；缺省 first，拼错当场报错。

    之前写成 `d.get("sample", "all")`，拼错（例如 `First`）会静默变成 all，
    于是 `--sample first` 的对照被悄悄换成了另一档。
    """
    if name is None:
        return "first"
    if name not in SAMPLE_MODES:
        raise ValueError(f"未知的 data.sample={name!r}，只能是 {SAMPLE_MODES}")
    return name


def sample_binding(trained, evaluating):
    """评测档与 checkpoint 训练档不一致时返回错误信息，否则 None。

    `trained` 为 None 表示 checkpoint 没记录这一档（059d3ea 之前的产物），不据此拒评。
    """
    if trained is None or trained == evaluating:
        return None
    return (
        f"评测档 sample={evaluating} 与 checkpoint 训练档 sample={trained} 不一致："
        "两臂不可比。请用训练时的档评测，或重新训练。"
    )


def predict_batch(model, batch):
    """bag 批次 → (类别 logits, 数值预测)。

    评测只有一种模型（TIPBag），所以只有一条路径：整袋进 predict_bag。
    单图情形是它的特例（bag 里有 1 张），不再需要单图分支。
    """
    return model.predict_bag(
        batch["images"], batch["bag"], batch["input"], batch["missing"]
    )