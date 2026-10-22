"""TIP baseline 的配置解析、模型加载与输出目录管理。"""

from pathlib import Path
import copy
import yaml
from models.tip import TIP


EXPERIMENTS = ("mean", "tip_direct")


def read_config(path):
    """读取 YAML；顶层配置同时用于 TIP 预训练与两个评测实验。"""
    cfg = yaml.safe_load(Path(path).read_text())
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
    """构建 TIP；model.kind=bag 时用一条记录一个样本的 TIPBag。"""
    if cfg["model"].get("kind") == "bag":
        from models.tip_bag import TIPBag

        return TIPBag(cfg, meta)
    return TIP(cfg, meta)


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
