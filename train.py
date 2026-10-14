import argparse
from pathlib import Path
import json
import time
import torch
import yaml
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from common import read_config, make_model
from data.dvm import DVMDataModule


def main():
    """统一训练入口：固定种子、加载数据/模型、可选热启动或续训，保存 checkpoint 与 CSV 指标。"""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dvm.yaml")
    p.add_argument("--set", nargs="*", default=[])
    args = p.parse_args()
    cfg = read_config(args.config, args.set)
    pl.seed_everything(cfg["seed"], workers=True)
    dm = DVMDataModule(cfg)
    model = make_model(cfg, dm.metadata)
    # 热启动只复制参数；续训则由 Lightning 恢复优化器、调度器和 epoch。
    if cfg["init_checkpoint"]:
        c = torch.load(cfg["init_checkpoint"], map_location="cpu", weights_only=False)
        assert c["hyper_parameters"]["metadata"] == dm.metadata
        assert c["hyper_parameters"]["cfg"]["model"] == cfg["model"]
        missing, unexpected = model.load_state_dict(c["state_dict"], strict=False)
        assert not unexpected and all(k.startswith(("tab_head.", "gate.")) for k in missing)
        # 新增表格专家由原重建头初始化，门控保持随机初始化。
        if cfg["method"] == "gated" and missing:
            model.tab_head.load_state_dict(model.predictor_tabular.state_dict())
    if cfg["resume"]:
        saved = torch.load(cfg["resume"], map_location="cpu", weights_only=False)[
            "hyper_parameters"
        ]
        assert saved["metadata"] == dm.metadata
        for key in ["model", "method", "stage", "loss", "optim", "gate"]:
            assert saved["cfg"][key] == cfg[key], f"Resume changed {key}"
        assert saved["cfg"]["trainer"]["max_epochs"] == cfg["trainer"]["max_epochs"], (
            "Resume must retain scheduler horizon."
        )
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "metadata.json").write_text(json.dumps(dm.metadata, indent=2))
    callback = ModelCheckpoint(
        dirpath=out / "checkpoints", monitor="val/loss", mode="min", filename="best", save_last=True
    )
    trainer = pl.Trainer(
        **cfg["trainer"],
        logger=CSVLogger(out, name="metrics"),
        callbacks=[callback, LearningRateMonitor(logging_interval="epoch")],
    )
    start = time.perf_counter()
    trainer.fit(model, datamodule=dm, ckpt_path=cfg["resume"])
    profile = {
        "seconds": time.perf_counter() - start,
        "parameters": sum(p.numel() for p in model.parameters()),
        "cuda_peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "best_checkpoint": callback.best_model_path,
        "status": "completed configured fit; not evidence of DVM reproduction",
    }
    (out / "profile.json").write_text(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
