"""评测 M6 的证据模型：与 evaluate.py 同一套掩码、同一套指标。"""

import argparse
import json
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from common import new_output_dir, read_config
from data.dvm import load_metadata
from data.evidence_data import EvidenceDataset, collate_evidence
from evaluate import metrics
from train_evidence import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tip_repro.yaml")
    p.add_argument("--checkpoint", required=True, help="TIP 主干")
    p.add_argument("--weights", required=True, help="train_evidence 产出的 best.ckpt")
    p.add_argument("--neighbors", required=True)
    p.add_argument("--gallery", required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--split", default="test")
    p.add_argument("--mask-rate", type=float)
    p.add_argument("--mechanism", default=None)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    cfg = read_config(a.config)
    cfg["data"]["sample"] = "first"
    cfg["data"]["batch_size"] = a.batch_size
    if a.num_workers is not None:
        cfg["data"]["num_workers"] = a.num_workers
    if a.mask_rate is not None:
        cfg["evaluation"]["mask_rate"] = a.mask_rate
    if a.mechanism is not None:
        cfg["evaluation"]["mechanism"] = a.mechanism
    meta = load_metadata(cfg["data"]["root"])
    nc = len(meta["categorical"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    saved = torch.load(a.weights, map_location="cpu", weights_only=False)
    model, _ = build_model(a.checkpoint, meta, saved.get("mode", "tokens"))
    missing, unexpected = model.load_state_dict(saved["params"], strict=False)
    if unexpected:
        raise RuntimeError(f"权重里有模型不认识的参数：{unexpected[:3]}")
    model.to(device).eval()

    ds = EvidenceDataset(
        cfg, a.split, f"{a.neighbors}/{a.split}.npz", a.gallery, k=a.k, evaluation=True
    )
    truth, mask = ds.record_x, ds.record_mask
    if a.limit:
        ds.records, ds.rows = ds.records[: a.limit], ds.rows[: a.limit]
        ds.heads, ds.ids = ds.heads[: a.limit], ds.ids[: a.limit]
        truth, mask = truth[: a.limit], mask[: a.limit]

    loader = DataLoader(
        ds,
        batch_size=a.batch_size,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
        collate_fn=collate_evidence,
    )
    out = new_output_dir(a.output)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    offsets = np.cumsum([0] + meta["cardinalities"][:-1])
    start = time.perf_counter()
    preds = []
    with torch.no_grad():
        for b in loader:
            cat, num = model.predict_evidence(
                b["images"].to(device),
                b["bag"].to(device),
                b["input"].to(device),
                b["missing"].to(device),
                b["ev_visual"].to(device),
                b["ev_values"].to(device),
                b["ev_dist"].to(device),
            )
            catpred = cat.argmax(-1) - torch.as_tensor(offsets, device=device)
            preds.append(torch.cat([catpred, num.squeeze(-1)], 1).cpu().numpy())
    pred = np.concatenate(preds)

    result = metrics(pred, truth, mask, meta)
    result.update(
        protocol=meta["protocol"],
        evaluation=cfg["evaluation"],
        sample=cfg["data"]["sample"],
        neighbors=a.neighbors,
        k=a.k,
        records=len(ds),
        achieved_mask_rate=float(mask.sum() / ds.record_observed.sum()),
        seconds=time.perf_counter() - start,
        parameters=sum(p.numel() for p in model.parameters()),
        device=str(device),
    )
    (out / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    np.savez_compressed(
        out / "predictions.npz",
        predictions=pred,
        targets=truth,
        mask=mask,
        sample_ids=np.array(ds.ids, dtype=str),
    )
    print(json.dumps(result["numerical_paper_standardized"], indent=2))


if __name__ == "__main__":
    main()
