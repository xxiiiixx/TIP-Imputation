"""M7.2：训练统一序列融合层（残差形式）。

冻结 TIP 主干与重建头，只训练新增的融合块、段嵌入、分数投影与零初始化的修正头。
训练时对邻居做随机污染，并把训练掩码调高，逼近测试的缺失分布。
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
from models.unified import TIPUnified

TRAINABLE = ("fusion_blocks.", "score_proj.", "nvis_proj.", "correction.", "seg_")
NEW = TRAINABLE


def build_model(checkpoint, metadata):
    c = torch.load(checkpoint, map_location="cpu", weights_only=False)
    spec = copy.deepcopy(c["hyper_parameters"]["cfg"])
    spec["model"]["resnet_weights"] = "none"
    model = TIPUnified(spec, metadata)
    missing, unexpected = model.load_state_dict(c["state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"checkpoint 有模型不认识的参数：{unexpected[:3]}")
    bad = [k for k in missing if not k.startswith(NEW)]
    if bad:
        raise RuntimeError(f"缺少非新增参数：{bad[:3]}")
    # 融合块用 TIP 的融合层权重初始化（同为 Block，只差 cross_attn）
    for ub, tb in zip(model.fusion_blocks, model.encoder_multimodal.transformer_blocks):
        ub.attn.load_state_dict(tb.attn.state_dict())
        ub.mlp.load_state_dict(tb.mlp.state_dict())
    return model, spec


def run_epoch(model, loader, device, optimizer=None, scheduler=None):
    total, count = 0.0, 0
    nc = model.nc
    sse = torch.zeros(13, device=device)
    cnt = torch.zeros(13, device=device)
    for b in loader:
        out = model.predict_unified(
            b["images"].to(device, non_blocking=True),
            b["bag"].to(device, non_blocking=True),
            b["input"].to(device, non_blocking=True),
            b["missing"].to(device, non_blocking=True),
            b["ev_visual"].to(device, non_blocking=True),
            b["ev_values"].to(device, non_blocking=True),
            b["ev_dist"].to(device, non_blocking=True),
        )
        target = b["target"].to(device, non_blocking=True)
        mask = b["mask"][:, nc:].to(device, non_blocking=True)
        err = (out[1].squeeze(-1) - target[:, nc:]) ** 2
        loss = (err * mask).sum() / mask.sum().clamp_min(1)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        total += loss.item() * len(mask)
        count += len(mask)
        sse += (err * mask).sum(0).detach()
        cnt += mask.sum(0)
    paper = float(torch.sqrt((sse / cnt.clamp_min(1)).mean()))
    return total / max(count, 1), paper


def set_train_mode(model, trainable):
    model.train()
    keep = {n.split(".")[0] for n in trainable}
    for name, module in model.named_children():
        if name not in keep:
            module.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tip_repro.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--neighbors", required=True)
    p.add_argument("--gallery", required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--fusion-lr", type=float, default=3e-5)
    p.add_argument("--correction-lr-scale", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--contaminate", type=float, default=0.2)
    p.add_argument("--train-mask-rate", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=2022)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--limit-batches", type=int)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    cfg = read_config(a.config)
    cfg["data"]["sample"] = "first"
    cfg["data"]["mask_rate"] = a.train_mask_rate
    if a.num_workers is not None:
        cfg["data"]["num_workers"] = a.num_workers
    meta = load_metadata(cfg["data"]["root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = EvidenceDataset(
        cfg, "train", f"{a.neighbors}/train.npz", a.gallery, k=a.k,
        training=True, contaminate=a.contaminate,
    )
    val_ds = EvidenceDataset(
        cfg, "val", f"{a.neighbors}/val.npz", a.gallery, k=a.k, evaluation=True
    )
    shared = dict(
        batch_size=a.batch_size,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
        collate_fn=collate_evidence,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **shared)
    val_loader = DataLoader(val_ds, shuffle=False, **shared)

    torch.manual_seed(a.seed)
    model, spec = build_model(a.checkpoint, meta)
    for n, p_ in model.named_parameters():
        p_.requires_grad = n.startswith(TRAINABLE)
    trainable = [n for n, p_ in model.named_parameters() if p_.requires_grad]
    named = [(n, p_) for n, p_ in model.named_parameters() if p_.requires_grad]
    model.to(device)

    def take(prefix):
        return [p_ for n, p_ in named if n.startswith(prefix)]

    groups = [
        {"params": take("fusion_blocks."), "lr": a.fusion_lr},
        {"params": take("correction."), "lr": a.lr * a.correction_lr_scale},
        {"params": take("score_proj.") + take("nvis_proj.") + take("seg_"), "lr": a.lr},
    ]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)

    steps = max(len(train_loader), 1)
    warm = max(int(a.warmup_epochs * steps), 1)
    total = max(a.epochs * steps, warm + 1)

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        progress = min((step - warm) / max(total - warm, 1), 1.0)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    out = new_output_dir(a.output)
    (out / "trainable.txt").write_text("\n".join(sorted(trainable)), encoding="utf-8")

    best, bad, start = float("inf"), 0, time.perf_counter()
    log = []
    for epoch in range(1, a.epochs + 1):
        set_train_mode(model, trainable)
        tr_mtr, tr_paper = run_epoch(model, train_loader, device, opt, scheduler)
        model.eval()
        with torch.no_grad():
            va_mtr, va_paper = run_epoch(model, val_loader, device)
        log.append(dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_mtr=tr_mtr,
                        val_mtr=va_mtr, train_paper=tr_paper, val_paper=va_paper))
        print(
            f"epoch {epoch:3d}  lr {opt.param_groups[0]['lr']:.2e}"
            f"  train {tr_mtr:.4f}/{tr_paper:.4f}  val {va_mtr:.4f}/{va_paper:.4f}",
            flush=True,
        )
        if va_paper < best - 1e-4:
            best, bad = va_paper, 0
            torch.save(
                {"params": {k: v for k, v in model.state_dict().items()
                            if k.startswith(TRAINABLE)},
                 "cfg": spec, "k": a.k, "epoch": epoch, "val_paper": va_paper},
                out / "best.ckpt",
            )
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {epoch}")
                break

    (out / "metrics.csv").write_text(
        "epoch,lr,train_mtr,val_mtr,train_paper,val_paper\n"
        + "\n".join(
            f"{r['epoch']},{r['lr']},{r['train_mtr']},{r['val_mtr']},"
            f"{r['train_paper']},{r['val_paper']}" for r in log
        ) + "\n",
        encoding="utf-8",
    )
    (out / "profile.json").write_text(
        json.dumps({
            "seconds": time.perf_counter() - start,
            "best_val_paper": best,
            "epochs": len(log),
            "k": a.k,
            "contaminate": a.contaminate,
            "train_mask_rate": a.train_mask_rate,
            "trainable_parameters": sum(p_.numel() for _, p_ in named),
            "frozen_parameters": sum(p_.numel() for p_ in model.parameters())
            - sum(p_.numel() for _, p_ in named),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"done → {out}")


if __name__ == "__main__":
    main()
