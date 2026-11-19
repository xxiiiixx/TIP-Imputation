"""M6.1：冻结 TIP 主干，只训练证据适配层与重建头。

邻居来自 build_neighbors.py 的缓存；主干权重来自 TIP checkpoint。
训练目标是同一个 MTR：只在人工遮盖的位置监督，数值 MSE + 类别交叉熵分别归约再平均。
"""

import argparse
import copy
import json
import math
import time

import torch
from torch.utils.data import DataLoader

from common import new_output_dir, read_config
from data.dvm import load_metadata
from data.evidence_data import EvidenceDataset, collate_evidence
from models.evidence import TIPEvidence, TIPEvidenceResidual
from models.losses import reconstruction

MODES = {
    "tokens": (TIPEvidence, ("evidence.", "predictor_tabular.")),
    "residual": (TIPEvidenceResidual, ("evidence.", "correction.")),
}


def build_model(checkpoint, metadata, mode="tokens"):
    """按 checkpoint 记录的结构建证据模型，再严格加载主干权重。"""
    cls, _ = MODES[mode]
    c = torch.load(checkpoint, map_location="cpu", weights_only=False)
    spec = copy.deepcopy(c["hyper_parameters"]["cfg"])
    spec["model"]["resnet_weights"] = "none"
    model = cls(spec, metadata)
    missing, unexpected = model.load_state_dict(c["state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"checkpoint 有模型不认识的参数：{unexpected[:3]}")
    extra = [k for k in missing if not k.startswith(("evidence.", "correction."))]
    if extra:
        raise RuntimeError(f"缺少非证据参数：{extra[:3]}")
    return model, spec


def set_train_mode(model, trainable):
    """训练态只给可训模块；冻结的 ResNet 保持在 eval，否则 BN 的 running stats 会被改。"""
    model.train()
    keep = {name.split(".")[0] for name in trainable}
    for name, module in model.named_children():
        if name not in keep:
            module.eval()


def run_epoch(model, loader, device, mode, optimizer=None, limit=None, scheduler=None):
    """一遍前向；optimizer 为 None 时是验证。

    返回 (MTR, paper)：MTR 用于和 TIP 的训练日志对照，paper 是评测口径
    （13 个连续字段各自 MSE 平均后开方），早停看后者。"""
    total, count = 0.0, 0
    nc = len(model.meta["cardinalities"])
    offsets = torch.cumsum(
        torch.tensor([0] + model.meta["cardinalities"][:-1], device=device), 0
    )
    sse = torch.zeros(13, device=device)
    cnt = torch.zeros(13, device=device)
    for step, b in enumerate(loader, 1):
        images = b["images"].to(device, non_blocking=True)
        bag = b["bag"].to(device, non_blocking=True)
        values = b["input"].to(device, non_blocking=True)
        missing = b["missing"].to(device, non_blocking=True)
        target = b["target"].to(device, non_blocking=True)
        mask = b["mask"].to(device, non_blocking=True)
        out = model.predict_evidence(
            images,
            bag,
            values,
            missing,
            b["ev_visual"].to(device, non_blocking=True),
            b["ev_values"].to(device, non_blocking=True),
            b["ev_dist"].to(device, non_blocking=True),
        )
        if mode == "residual":
            # 类别已完全交给 TIP，残差版只监督数值字段。
            diff = (out[1].squeeze(-1) - target[:, nc:]) ** 2
            loss = (diff * mask[:, nc:]).sum() / mask[:, nc:].sum().clamp_min(1)
        else:
            loss = reconstruction(out, target, mask, offsets)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        total += loss.item() * len(images)
        count += len(images)
        num_mask = mask[:, nc:]
        sse += (((out[1].squeeze(-1) - target[:, nc:]) ** 2) * num_mask).sum(0).detach()
        cnt += num_mask.sum(0)
        if limit and step >= limit:
            break
    paper = float(torch.sqrt((sse / cnt.clamp_min(1)).mean()))
    return total / max(count, 1), paper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tip_repro.yaml")
    p.add_argument("--checkpoint", required=True, help="TIP 主干")
    p.add_argument("--neighbors", required=True, help="build_neighbors 产物目录")
    p.add_argument("--gallery", required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--mode", choices=tuple(MODES), default="residual")
    p.add_argument("--seed", type=int, default=2022)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument(
        "--correction-lr-scale", type=float, default=0.05,
        help="修正头的学习率相对系数；零初始化 + Adam 每步位移约等于 lr，太大会一步把输出推歪",
    )
    p.add_argument(
        "--unfreeze", choices=("fusion",), action="append",
        help="额外解冻的模块；fusion=跨模态融合层（M6.2）",
    )
    p.add_argument("--fusion-lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument(
        "--evidence-dropout", type=float, default=0.5,
        help="训练时每个邻居被整条丢弃的概率；迫使模型组合多个邻居而不是盯一个抄",
    )
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--schedule", choices=("none", "cosine"), default="cosine")
    p.add_argument("--num-workers", type=int)
    p.add_argument("--limit-batches", type=int, help="冒烟用：每轮只跑这么多批")
    p.add_argument("--output", required=True)
    a = p.parse_args()

    cfg = read_config(a.config)
    if a.num_workers is not None:
        cfg["data"]["num_workers"] = a.num_workers
    meta = load_metadata(cfg["data"]["root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = EvidenceDataset(
        cfg, "train", f"{a.neighbors}/train.npz", a.gallery, k=a.k, training=True
    )
    val_ds = EvidenceDataset(
        cfg, "val", f"{a.neighbors}/val.npz", a.gallery, k=a.k, evaluation=True
    )
    loader = dict(
        batch_size=a.batch_size,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
        collate_fn=collate_evidence,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader)
    val_loader = DataLoader(val_ds, shuffle=False, **loader)

    torch.manual_seed(a.seed)
    model, spec = build_model(a.checkpoint, meta, a.mode)
    model.evidence_dropout = a.evidence_dropout
    prefixes = list(MODES[a.mode][1])
    if a.unfreeze and "fusion" in a.unfreeze:
        prefixes.append("encoder_multimodal.")
    for name, p_ in model.named_parameters():
        p_.requires_grad = name.startswith(tuple(prefixes))
    trainable = [n for n, p_ in model.named_parameters() if p_.requires_grad]
    named = [(n, p_) for n, p_ in model.named_parameters() if p_.requires_grad]
    model.to(device)

    def take(prefix):
        return [p_ for n, p_ in named if n.startswith(prefix)]

    groups = []
    if take("evidence."):
        groups.append({"params": take("evidence."), "lr": a.lr})
    if take("correction."):
        groups.append({"params": take("correction."), "lr": a.lr * a.correction_lr_scale})
    if take("predictor_tabular."):
        groups.append({"params": take("predictor_tabular."), "lr": a.lr})
    if take("encoder_multimodal."):
        groups.append({"params": take("encoder_multimodal."), "lr": a.fusion_lr})
    if not groups:
        raise RuntimeError("没有任何可训参数")
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
    steps = max(len(train_loader), 1)
    warm = max(int(a.warmup_epochs * steps), 1)
    total = max(a.epochs * steps, warm + 1)

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        progress = min((step - warm) / max(total - warm, 1), 1.0)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = (
        torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda) if a.schedule == "cosine" else None
    )
    out = new_output_dir(a.output)
    (out / "trainable.txt").write_text("\n".join(sorted(
        n for n, p_ in model.named_parameters() if p_.requires_grad
    )), encoding="utf-8")

    best, bad, start = float("inf"), 0, time.perf_counter()
    log = []
    for epoch in range(1, a.epochs + 1):
        set_train_mode(model, trainable)
        train_mtr, train_paper = run_epoch(
            model, train_loader, device, a.mode, opt, a.limit_batches, scheduler
        )
        model.eval()
        with torch.no_grad():
            val_mtr, val_paper = run_epoch(
                model, val_loader, device, a.mode, None, a.limit_batches
            )
        log.append(
            {"epoch": epoch, "train_mtr": train_mtr, "val_mtr": val_mtr,
             "train_paper": train_paper, "val_paper": val_paper,
             "lr": opt.param_groups[0]["lr"]}
        )
        print(
            f"epoch {epoch:3d}  lr {opt.param_groups[0]['lr']:.2e}"
            f"  train mtr {train_mtr:.4f} paper {train_paper:.4f}"
            f"  val mtr {val_mtr:.4f} paper {val_paper:.4f}", flush=True,
        )
        if val_paper < best - 1e-4:
            best, bad = val_paper, 0
            torch.save(
                {
                    "params": {k: v for k, v in model.state_dict().items()
                               if k.startswith(tuple(prefixes))},
                    "cfg": spec,
                    "mode": a.mode,
                    "k": a.k,
                    "epoch": epoch,
                    "val_paper": val_paper,
                    "val_mtr": val_mtr,
                },
                out / "best.ckpt",
            )
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {epoch}")
                break

    (out / "metrics.csv").write_text(
        "epoch,lr,train_mtr,val_mtr,train_paper,val_paper\n" + "\n".join(
            f"{r['epoch']},{r['lr']},{r['train_mtr']},{r['val_mtr']},"
            f"{r['train_paper']},{r['val_paper']}"
            for r in log
        ) + "\n",
        encoding="utf-8",
    )
    (out / "profile.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - start,
                "best_val_paper": best,
                "epochs": len(log),
                "k": a.k,
                "mode": a.mode,
                "seed": a.seed,
                "trainable_parameters": sum(p_.numel() for _, p_ in named),
                "frozen_parameters": sum(p_.numel() for p_ in model.parameters())
                - sum(p_.numel() for _, p_ in named),
                "unfreeze": a.unfreeze or [],
                "evidence_dropout": a.evidence_dropout,
                "batch_size": a.batch_size,
                "weight_decay": a.weight_decay,
                "schedule": a.schedule,
                "warmup_epochs": a.warmup_epochs,
                "checkpoint": a.checkpoint,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"done → {out}")


if __name__ == "__main__":
    main()
