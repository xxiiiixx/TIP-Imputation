from pathlib import Path
import copy
import yaml
from models.tip import TIP, TabularOnly
from models.imputer import UtilityGatedTIP


EXPERIMENTS = ("mean", "tip_direct", "tip_full", "tip_frozen", "fug", "fug_frozen")


def read_config(path, overrides=(), experiment=None):
    """读取并覆盖已有配置键，再解析命名实验与适配参数；所有路径由 YAML 提供。"""
    cfg = yaml.safe_load(Path(path).read_text())
    cfg.setdefault("freeze_backbone", False)
    for item in overrides:
        key, raw = item.split("=", 1)
        parts, node = key.split("."), cfg
        for p in parts[:-1]:
            node = node[p]
        if parts[-1] not in node:
            raise KeyError(key)
        node[parts[-1]] = yaml.safe_load(raw)
    if experiment is not None:
        if experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {experiment}")
        plan = cfg["experiments"]
        run = plan[experiment]
        cfg["stage"] = "impute"
        cfg["method"] = "gated" if experiment in ("fug", "fug_frozen") else "tip"
        cfg["freeze_backbone"] = experiment == "tip_frozen"
        cfg["init_checkpoint"] = None if cfg["resume"] else plan["pretrained_checkpoint"]
        ev = cfg["evaluation"]
        ev["output"] = run["evaluation_output"]
        ev["baseline"] = "mean_mode" if experiment == "mean" else None
        ev["checkpoint"] = None if experiment == "mean" else plan["pretrained_checkpoint"]
        if experiment in ("tip_full", "tip_frozen", "fug", "fug_frozen"):
            cfg["output"] = run["output"]
            ev["checkpoint"] = str(Path(run["output"]) / "checkpoints" / "best.ckpt")
        if experiment in ("fug", "fug_frozen"):
            cfg["gate"]["shuffle_probability"] = plan["fug_shuffle_probability"]
        if experiment == "fug_frozen":
            # FUG 独立开关；不复用或修改 TIP 的 freeze_backbone。
            cfg["gate"]["freeze_pretrained"] = run["freeze_pretrained"]
            assert cfg["gate"]["freeze_pretrained"] is True
    # 填补适配拥有独立超参；旧的预训练 optim/trainer 不决定后训练行为。
    if cfg["stage"] == "impute":
        cfg["optim"] = copy.deepcopy(cfg["adaptation"]["optim"])
        cfg["trainer"]["max_epochs"] = cfg["adaptation"]["max_epochs"]
        cfg["early_stopping"] = copy.deepcopy(cfg["adaptation"]["early_stopping"])
    assert not (cfg["resume"] and cfg["init_checkpoint"]), "Choose resume OR init_checkpoint."
    assert cfg["method"] in ("tip", "tabular", "gated")
    assert cfg["stage"] in ("pretrain", "impute")
    assert isinstance(cfg["freeze_backbone"], bool)
    assert not cfg["freeze_backbone"] or (cfg["stage"] == "impute" and cfg["method"] == "tip")
    assert cfg["stage"] != "pretrain" or cfg["method"] == "tip", (
        "Pretrain is the unmodified TIP objective."
    )
    assert cfg["trainer"]["devices"] == 1, (
        "Single-device protocol; distributed contrastive negatives not implemented."
    )
    assert cfg["trainer"]["max_epochs"] > cfg["optim"]["warmup_epochs"] >= 0
    assert cfg["optim"].get("scheduler", "warmup_cosine") in ("none", "warmup_cosine")
    assert cfg["optim"]["lr"] > 0 and cfg["optim"]["weight_decay"] >= 0
    assert cfg["optim"].get("scheduler") != "none" or cfg["optim"]["warmup_epochs"] == 0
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


def new_output_dir(path):
    """原子创建本次输出目录；已有目录（即使为空）、文件或链接均拒绝覆盖。"""
    out = Path(path)
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Output already exists: {out}. 请在 YAML 中设置新的输出目录；不会覆盖旧实验。"
        ) from exc
    return out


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


