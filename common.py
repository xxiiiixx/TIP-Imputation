"""TIP baseline 的配置解析、模型加载与输出目录管理。"""

from pathlib import Path
import copy
import yaml


EXPERIMENTS = ("mean", "tip_direct")


def _deep_merge(base, override):
    """子配置覆盖父配置；dict 递归合并，其余类型整体替换。"""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load(path):
    """读取 YAML；顶层 `base:` 指向同目录的父配置，先展开父配置再覆盖。"""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = cfg.pop("base", None)
    if parent:
        cfg = _deep_merge(_load(path.parent / parent), cfg)
    return cfg


def read_config(path):
    """读取 YAML（自动展开 base）；顶层配置同时用于 TIP 预训练与两个评测实验。"""
    cfg = _load(path)
    if cfg["resume"] and cfg["init_checkpoint"]:
        raise ValueError("resume 与 init_checkpoint 只能设置一个。")
    if cfg["trainer"]["devices"] != 1:
        raise ValueError("当前对比学习使用单设备批内负样本，请设置 devices: 1。")
    return cfg


def experiment_config(path, experiment):
    """在顶层配置上解析一个评测实验：输出目录、checkpoint 或 mean 基线。"""
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment}")
    cfg = read_config(path)
    plan, ev = cfg["experiments"], cfg["evaluation"]
    ev["output"] = plan[experiment]["evaluation_output"]
    ev["baseline"] = "mean_mode" if experiment == "mean" else None
    ev["checkpoint"] = None if experiment == "mean" else plan["pretrained_checkpoint"]
    return cfg


def new_output_dir(path):
    """原子创建输出目录；已有目录、文件或链接均拒绝覆盖。"""
    out = Path(path)
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Output already exists: {out}. 请在 YAML 中设置新的输出目录；不会覆盖旧实验。"
        ) from exc
    return out


def make_model(cfg, meta):
    """只构建 TIPBag。

    1:1 产物就是 bag 只有一张图的特例（models/tip_bag.py 的 ag() 单图时
    与 TIP.image() 逐位相等），所以框架只剩一套：模型永远是 TIPBag，
    官方 checkpoint（aggregate=mean 时参数集合与 TIP 完全相同）可直接 strict 加载。
    """
    from models.tip_bag import TIPBag

    return TIPBag(cfg, meta)


def load_model(checkpoint, cfg, meta):
    """严格恢复参数及训练词典；模型结构来自 checkpoint，评测协议来自调用端。"""
    import torch

    c = torch.load(checkpoint, map_location="cpu", weights_only=False)
    saved = c["hyper_parameters"]
    if saved["metadata"] != meta:
        raise ValueError("Checkpoint preprocessing metadata differs.")
    spec = copy.deepcopy(saved["cfg"])
    spec["model"]["resnet_weights"] = "none"
    model = make_model(spec, meta)
    model.load_state_dict(c["state_dict"], strict=True)
    return model
