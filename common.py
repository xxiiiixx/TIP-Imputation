from pathlib import Path
import copy
import yaml
from models.tip import TIP, TabularOnly
from models.imputer import UtilityGatedTIP


def read_config(path, overrides=()):
    """读取 YAML 并覆盖已有键，例如 --set data.batch_size=32；拒绝拼错的键。"""
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, raw = item.split("=", 1)
        parts, node = key.split("."), cfg
        for p in parts[:-1]:
            node = node[p]
        if parts[-1] not in node:
            raise KeyError(key)
        node[parts[-1]] = yaml.safe_load(raw)
    assert not (cfg["resume"] and cfg["init_checkpoint"]), "Choose resume OR init_checkpoint."
    assert cfg["method"] in ("tip", "tabular", "gated")
    assert cfg["stage"] in ("pretrain", "impute")
    assert cfg["stage"] != "pretrain" or cfg["method"] == "tip", (
        "Pretrain is the unmodified TIP objective."
    )
    assert cfg["trainer"]["devices"] == 1, (
        "Single-device protocol; distributed contrastive negatives not implemented."
    )
    assert cfg["trainer"]["max_epochs"] > cfg["optim"]["warmup_epochs"] >= 0
    assert cfg["model"]["dim"] % cfg["model"]["heads"] == 0
    assert cfg["data"]["batch_size"] >= 2
    assert 0 <= cfg["data"]["mask_rate"] <= 1
    assert all(w >= 0 for w in cfg["loss"]["weights"]) and sum(cfg["loss"]["weights"]) > 0
    selection = cfg["early_stopping"]
    assert selection["monitor"] in ("val/mtr", "val/loss")
    assert isinstance(selection["enabled"], bool)
    assert isinstance(selection["patience"], int) and selection["patience"] > 0
    assert selection["min_delta"] >= 0
    return cfg


def make_model(cfg, meta):
    """根据既有 method 配置构建 TIP、去图像消融或门控原型，不引入注册系统。"""
    return {"tip": TIP, "tabular": TabularOnly, "gated": UtilityGatedTIP}[cfg["method"]](cfg, meta)


def load_model(checkpoint, cfg, meta):
    """从 checkpoint 恢复模型结构与权重，严格核对预处理 metadata；cfg 用于调用端数据配置。"""
    import torch

    c = torch.load(checkpoint, map_location="cpu", weights_only=False)
    saved = c["hyper_parameters"]
    assert saved["metadata"] == meta, "Checkpoint preprocessing metadata differs."
    spec = copy.deepcopy(saved["cfg"])
    spec["model"]["resnet_weights"] = "none"  # weights come from checkpoint; no download
    model = make_model(spec, meta)
    model.load_state_dict(c["state_dict"], strict=True)
    return model
