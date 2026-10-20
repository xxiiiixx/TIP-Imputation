import argparse
import json
import time
import torch
import yaml
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from common import EXPERIMENTS, read_config, make_model, new_output_dir
from data.dvm import DVMDataModule


def run_stage(model, dm, cfg, out, stage_name, epochs, monitor, patience, resume=None):
    """训练一个阶段，返回 (best_checkpoint, profile)。

    每个阶段独立建 Trainer 与 ModelCheckpoint，因此选模指标可以按阶段指定：
    阶段一只看 val/tabular（此时 beta 冻结为 0，val/mtr 是常数，无法用于选模），
    阶段二才看 val/mtr。
    """
    callback = ModelCheckpoint(
        dirpath=out / f"checkpoints_{stage_name}", monitor=monitor, mode="min",
        filename="best", save_last=True, save_top_k=1,
        save_on_train_epoch_end=False, enable_version_counter=False,
    )
    callbacks = [callback, LearningRateMonitor(logging_interval="epoch")]
    if patience is not None:
        callbacks.append(EarlyStopping(
            monitor=monitor, mode="min", patience=patience,
            min_delta=cfg["early_stopping"]["min_delta"],
            check_on_train_epoch_end=False, strict=True, check_finite=True, verbose=True,
        ))
    trainer_cfg = dict(cfg["trainer"])
    trainer_cfg["max_epochs"] = epochs
    # 填补适配的 optimizer 配置是 scheduler=none（见 configs/dvm.yaml 的
    # adaptation.optim），因此这里不需要同步 cfg["trainer"]["max_epochs"]；
    # 保持 cfg 不变，checkpoint 里保存的仍是原始配置。
    trainer = pl.Trainer(
        **trainer_cfg,
        logger=CSVLogger(out, name=f"metrics_{stage_name}"),
        callbacks=callbacks,
    )
    start = time.perf_counter()
    trainer.fit(model, datamodule=dm, ckpt_path=resume)
    return callback.best_model_path, {
        "stage": stage_name,
        "monitor": monitor,
        "epochs_completed": trainer.current_epoch,
        "early_stopped": bool(trainer.should_stop),
        "best_checkpoint": callback.best_model_path,
        "best_score": (
            float(callback.best_model_score)
            if callback.best_model_score is not None else None
        ),
        "seconds": time.perf_counter() - start,
    }


def main():
    """
    统一训练入口。

    负责解析配置、初始化随机种子、构建数据模块和模型，并根据配置执行热启动或断点续训。
    训练过程中保存 checkpoint、CSV 指标以及运行性能信息。

    Notes:
        - 热启动仅加载模型参数，不恢复优化器状态和训练进度。
        - 续训通过 Lightning checkpoint 恢复完整训练状态，要求关键配置保持一致。
    """
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dvm.yaml")
    p.add_argument("--experiment", choices=EXPERIMENTS)
    args = p.parse_args()

    if args.experiment in ("mean", "tip_direct"):
        p.error("mean 和 tip_direct 不训练，请使用 evaluate.py。")
    cfg = read_config(args.config, experiment=args.experiment)
    # 在加载数据、权重及启动训练前拒绝复用已有目录，包括 resume。
    out = new_output_dir(cfg["output"])

    # 固定随机性，确保数据划分、初始化和训练过程可复现。
    pl.seed_everything(cfg["seed"], workers=True)

    dm = DVMDataModule(cfg)
    model = make_model(cfg, dm.metadata)

    # 热启动只复制模型权重，适用于基于已有模型初始化新任务。
    # 与 resume 不同，此处不会恢复优化器、学习率状态和 epoch。
    if cfg["init_checkpoint"]:
        c = torch.load(cfg["init_checkpoint"], map_location="cpu", weights_only=False)

        if c["hyper_parameters"]["metadata"] != dm.metadata:
            raise ValueError("Checkpoint preprocessing metadata differs.")
        if c["hyper_parameters"]["cfg"]["model"] != cfg["model"]:
            raise ValueError("初始化权重与当前 model 配置不一致。")
        # 严格加载整个 TIP；FUG 新模块保持初始化值，表格头复制已加载的 TIP 头。
        if cfg["method"] == "gated":
            pretrained = make_model(c["hyper_parameters"]["cfg"], dm.metadata)
            pretrained.load_state_dict(c["state_dict"], strict=True)
            model.load_state_dict({**model.state_dict(), **pretrained.state_dict()}, strict=True)
            model.tab_head.load_state_dict(model.predictor_tabular.state_dict())
            del pretrained
        else:
            model.load_state_dict(c["state_dict"], strict=True)

    # 续训恢复优化器及 callback 状态；新输出目录保存本次运行的文件。
    # 两阶段模式已在上面显式拒绝 resume，此分支只用于单阶段。
    if cfg["resume"] and not cfg.get("fug_stages"):
        saved = torch.load(cfg["resume"], map_location="cpu", weights_only=False)["hyper_parameters"]
        if saved["metadata"] != dm.metadata:
            raise ValueError("Checkpoint preprocessing metadata differs.")
        for key in ("model", "method", "stage", "loss", "gate", "optim", "early_stopping"):
            if saved["cfg"][key] != cfg[key]:
                raise ValueError(f"Resume changed {key}")
        if saved["cfg"]["trainer"]["max_epochs"] != cfg["trainer"]["max_epochs"]:
            raise ValueError("Resume changed max_epochs.")

    print(f"输出目录: {out}")

    # 保存本次实验配置和数据元信息，保证结果可追溯。
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "metadata.json").write_text(json.dumps(dm.metadata, indent=2))

    stages = cfg.get("fug_stages")
    if stages:
        # 两阶段：先让表格头收敛，再训练门控。阶段一的门控被冻结，
        # 因此 beta 恒为 0、融合预测严格等于 TIP，选模必须看 val/tabular。
        if cfg["resume"]:
            # 两阶段每段 train max_epochs 不同，而 resume 的校验要求它与当前
            # 配置一致；同时恢复两个 Trainer 的优化器状态没有明确语义。
            # 因此明确拒绝，而不是让它在半途抛一个难懂的错。
            raise ValueError(
                "两阶段训练不支持 resume；请先删除配置里的 stages，或改新的输出目录重训。"
            )
        profile = {"stages": []}
        start = time.perf_counter()
        for spec in stages:
            name = spec["name"]
            model.set_stage(name)
            print(f"=== 阶段 {name}：epochs={spec['epochs']} monitor={spec['monitor']} ===")
            best, info = run_stage(
                model, dm, cfg, out, name,
                epochs=spec["epochs"],
                monitor=spec["monitor"],
                patience=spec.get("patience"),
                resume=cfg["resume"] if name == stages[0]["name"] else None,
            )
            info["best_checkpoint"] = str(best)
            profile["stages"].append(info)
            if name != stages[-1]["name"]:
                # 下一阶段必须从本阶段的最优权重出发，而不是最后一轮：
                # 阶段末轮可能已在验证集上开始过拟合。
                if not best:
                    raise RuntimeError(f"Stage {name} produced no checkpoint; cannot continue.")
                state = torch.load(best, map_location="cpu", weights_only=False)["state_dict"]
                missing, unexpected = model.load_state_dict(state, strict=False)
                if unexpected:
                    raise RuntimeError(f"Stage {name} checkpoint has unknown tensors: {unexpected}")
                print(f"阶段 {name} 最优权重已载入，进入下一阶段")
                # 新阶段的 Trainer 重建优化器，不继承上一阶段的优化器与调度状态。
                cfg["resume"] = None
        profile["seconds"] = time.perf_counter() - start
        profile["parameters"] = sum(p.numel() for p in model.parameters())
        profile["trainable_parameters"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        profile["cuda_peak_bytes"] = (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        )
        (out / "profile.json").write_text(json.dumps(profile, indent=2))
        print(f"两阶段完成；best checkpoint: {profile['stages'][-1]['best_checkpoint']}")
        return

    selection = cfg["early_stopping"]
    callback = ModelCheckpoint(
        dirpath=out / "checkpoints", monitor=selection["monitor"], mode="min",
        filename="best", save_last=True, save_top_k=1,
        save_on_train_epoch_end=False, enable_version_counter=False,
    )
    callbacks = [callback, LearningRateMonitor(logging_interval="epoch")]
    if selection["enabled"]:
        callbacks.append(EarlyStopping(
            monitor=selection["monitor"], mode="min",
            patience=selection["patience"], min_delta=selection["min_delta"],
            check_on_train_epoch_end=False, strict=True, check_finite=True, verbose=True,
        ))

    trainer = pl.Trainer(
        **cfg["trainer"],
        logger=CSVLogger(out, name="metrics"),
        callbacks=callbacks,
    )

    start = time.perf_counter()

    # ckpt_path 用于恢复完整训练状态；未指定时执行新的训练流程。
    trainer.fit(model, datamodule=dm, ckpt_path=cfg["resume"])

    profile = {
        "seconds": time.perf_counter() - start,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "cuda_peak_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "best_checkpoint": callback.best_model_path,
        "monitor": selection["monitor"],
        "best_score": float(callback.best_model_score) if callback.best_model_score is not None else None,
        "epochs_completed": trainer.current_epoch,
        "early_stopped": bool(trainer.should_stop),
    }

    # 保存训练性能统计，便于实验对比和资源分析。
    (out / "profile.json").write_text(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()


