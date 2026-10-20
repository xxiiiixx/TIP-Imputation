"""三个实验的配置、模型加载和输出目录管理。"""

from pathlib import Path
import copy
import yaml
from models.tip import TIP
from models.imputer import FrozenGatedTIP


EXPERIMENTS = ("mean", "tip_direct", "fug_frozen")


def read_config(path, experiment=None):
    """读取 YAML；不传 experiment 为 TIP 预训练，传入后解析对应填补实验。"""
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["freeze_backbone"] = False
    cfg["stage"], cfg["method"] = "pretrain", "tip"
    if experiment is not None:
        if experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment: {experiment}")
        plan, ev = cfg["experiments"], cfg["evaluation"]
        run = plan[experiment]
        cfg["stage"] = "impute"
        cfg["method"] = "gated" if experiment == "fug_frozen" else "tip"
        cfg["init_checkpoint"] = None if cfg["resume"] else plan["pretrained_checkpoint"]
        ev["output"] = run["evaluation_output"]
        ev["baseline"] = "mean_mode" if experiment == "mean" else None
        ev["checkpoint"] = None if experiment == "mean" else plan["pretrained_checkpoint"]
        if experiment == "fug_frozen":
            cfg["output"] = run["output"]
            # 两阶段训练的各阶段输出、轮数与监控指标；缺省时不启用。
            cfg["fug_stages"] = run.get("stages")
            # 两阶段时各阶段写自己的 checkpoints_<stage>/，评测应读最后一个阶段。
            final = cfg["fug_stages"][-1]["name"] if cfg["fug_stages"] else None
            sub = f"checkpoints_{final}" if final else "checkpoints"
            ev["checkpoint"] = str(Path(run["output"]) / sub / "best.ckpt")
        cfg["optim"] = copy.deepcopy(cfg["adaptation"]["optim"])
        cfg["trainer"]["max_epochs"] = cfg["adaptation"]["max_epochs"]
        cfg["early_stopping"] = copy.deepcopy(cfg["adaptation"]["early_stopping"])
    if cfg["resume"] and cfg["init_checkpoint"]:
        raise ValueError("resume 与 init_checkpoint 只能设置一个。")
    if cfg["trainer"]["devices"] != 1:
        raise ValueError("当前对比学习使用单设备批内负样本，请设置 devices: 1。")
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
    """构建 TIP 或冻结 TIP 的新版 FUG，checkpoint 按保存时的配置恢复。"""
    return {"tip": TIP, "gated": FrozenGatedTIP}[cfg["method"]](cfg, meta)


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
