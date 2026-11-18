"""冻结主干，只训重建头与池化模块。

用途：回答「注意力能否在冻结特征上学会选图」。加载一个已预训练的 checkpoint，
冻住全部主干，只放开 `predictor_tabular` 与（aggregate=attention 时的）`bag_attention`，
损失只用 MTR——ITC/ITM 的投影头同样冻结，跑它们不产生梯度。

与 train.py 的区别：不做 strict 加载（新初始化的注意力层在 checkpoint 里不存在），
且优化器只覆盖 requires_grad 的参数。
"""

import argparse
import json
import time

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger

from common import new_output_dir, read_config
from data.tipbag_data import TIPBagDataModule
from models.losses import reconstruction
from models.tipbag import TIPBag

TRAINABLE = ("predictor_tabular", "bag_attention")


class FrozenMTR(TIPBag):
    """只算 MTR 的前向；日志键沿用 `train/mtr`、`val/mtr`，早停与保存逻辑不变。"""

    def mtr_loss(self, batch):
        _, f, _, _ = self.bag(batch["images"], batch["bag"])
        t = self.encoder_tabular(batch["input"], batch["missing"], batch["missing"])
        pred = self.predictor_tabular(self.encoder_multimodal(t, f))
        return reconstruction(pred, batch["target"], batch["mask"], self.encoder_tabular.cat_offsets)

    def _step(self, batch, split):
        loss = self.mtr_loss(batch)
        self.log(f"{split}/mtr", loss, on_step=False, on_epoch=True,
                 batch_size=len(batch["images"]))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dvm.yaml")
    p.add_argument("--init", required=True, help="预训练 checkpoint（主干来源）")
    p.add_argument("--aggregate", choices=("mean", "attention"), required=True,
                   help="池化方式；attention 会新建随机初始化的 bag_attention")
    p.add_argument("--output", required=True)
    p.add_argument("--max-epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=10)
    p.add_argument("--limit-train-batches", type=int, help="短训冒烟用")
    p.add_argument("--limit-val-batches", type=int, help="短训冒烟用")
    a = p.parse_args()

    cfg = read_config(a.config)
    cfg["model"]["aggregate"] = a.aggregate
    cfg["optim"]["lr"] = a.lr
    cfg["optim"]["warmup_epochs"] = 0
    cfg["optim"]["weight_decay"] = 0.0
    cfg["trainer"]["max_epochs"] = a.max_epochs
    cfg["trainer"]["deterministic"] = False
    cfg["data"]["batch_size"] = a.batch_size
    cfg["data"]["num_workers"] = a.num_workers
    if a.limit_train_batches is not None:
        cfg["trainer"]["limit_train_batches"] = a.limit_train_batches
    if a.limit_val_batches is not None:
        cfg["trainer"]["limit_val_batches"] = a.limit_val_batches

    dm = TIPBagDataModule(cfg)
    model = FrozenMTR(cfg, dm.metadata)

    saved = torch.load(a.init, map_location="cpu", weights_only=False)
    if saved["hyper_parameters"]["metadata"] != dm.metadata:
        raise ValueError("Checkpoint preprocessing metadata differs.")
    missing, unexpected = model.load_state_dict(saved["state_dict"], strict=False)
    if unexpected:
        raise ValueError(f"checkpoint 有模型里不存在的参数：{unexpected}")
    stray = [k for k in missing if not k.startswith("bag_attention.")]
    if stray:
        raise ValueError(f"checkpoint 缺少非注意力参数：{stray}")

    trainable = []
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(TRAINABLE)
        if param.requires_grad:
            trainable.append(name)
    print(f"可训练参数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"可训练模块: {sorted({n.split('.')[0] for n in trainable})}")

    out = new_output_dir(a.output)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (out / "metadata.json").write_text(json.dumps(dm.metadata, indent=2), encoding="utf-8")
    (out / "finetune.json").write_text(
        json.dumps({"init": a.init, "aggregate": a.aggregate,
                    "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)},
                   indent=2), encoding="utf-8")

    ckpt = ModelCheckpoint(dirpath=out / "checkpoints", monitor="val/mtr", mode="min",
                           filename="best", save_last=True, save_top_k=1,
                           save_on_train_epoch_end=False, enable_version_counter=False)
    callbacks = [ckpt, LearningRateMonitor(logging_interval="epoch"),
                 EarlyStopping(monitor="val/mtr", mode="min", patience=a.patience,
                               min_delta=a.min_delta, check_on_train_epoch_end=False,
                               strict=True, check_finite=True, verbose=True)]
    trainer = pl.Trainer(**cfg["trainer"], logger=CSVLogger(out, name="metrics", version=""),
                         callbacks=callbacks)

    start = time.perf_counter()
    trainer.fit(model, datamodule=dm)

    profile = {
        "seconds": time.perf_counter() - start,
        "init": a.init,
        "aggregate": a.aggregate,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "best_checkpoint": ckpt.best_model_path,
        "best_score": float(ckpt.best_model_score) if ckpt.best_model_score is not None else None,
        "epochs_completed": trainer.current_epoch,
        "early_stopped": bool(trainer.should_stop),
    }
    (out / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
