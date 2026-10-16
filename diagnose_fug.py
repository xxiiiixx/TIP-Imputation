"""只读诊断 FUG：固定 TIP 一致性、分专家评测和逐字段门控统计，不训练或改写权重。"""

import argparse
import json
import numpy as np
import pandas as pd
import torch
import yaml
import pytorch_lightning as pl
from common import read_config, load_model, new_output_dir
from data.dvm import DVMDataset, DVMDataModule, load_metadata
from evaluate import metrics
from models.losses import cell_errors


def decode(out, meta, strategy):
    """类别 logits [B,C,K]、数值 [B,N,1] → 字段局部 ID/标准化数值 [B,C+N]。"""
    cat, num = out
    offsets = np.cumsum([0] + meta["cardinalities"][:-1])
    if strategy == "global":
        labels = cat.argmax(-1) - torch.as_tensor(offsets, device=cat.device)
    elif strategy == "legal":
        labels = torch.stack([
            cat[:, j, off:off + k].argmax(-1)
            for j, (off, k) in enumerate(zip(offsets, meta["cardinalities"]))
        ], 1)
    else:
        raise ValueError(f"Unknown categorical decoding: {strategy}")
    return torch.cat([labels, num.squeeze(-1)], 1).cpu().numpy()


def gate_statistics(weights, errors, mask, meta, temperature):
    """按字段只统计评测 Mask；误差为类别 NLL 或标准化数值平方误差。"""
    rows = []
    for j, field in enumerate(meta["categorical"] + meta["numerical"]):
        valid = mask[:, j]
        row = {"field": field, "n": int(valid.sum()),
               "loss_type": "NLL" if j < len(meta["categorical"]) else "standardized_squared_error"}
        if valid.any():
            w = weights[valid, j]
            et, em, ef = (errors[k][valid, j] for k in ("tabular", "multimodal", "mixture"))
            better_t, better_m = et < em, em < et
            q = 1 / (1 + np.exp(-np.clip((et - em) / temperature, -80, 80)))
            row.update(
                multimodal_weight_mean=float(w.mean()),
                multimodal_weight_p10=float(np.quantile(w, 0.1)),
                multimodal_weight_median=float(np.median(w)),
                multimodal_weight_p90=float(np.quantile(w, 0.9)),
                tabular_better_n=int(better_t.sum()),
                multimodal_better_n=int(better_m.sum()),
                tied_n=int((et == em).sum()),
                tabular_better_fraction=float(better_t.mean()),
                weight_when_tabular_better=float(w[better_t].mean()) if better_t.any() else None,
                weight_when_multimodal_better=float(w[better_m].mean()) if better_m.any() else None,
                utility_target_mean=float(q.mean()),
                mixture_minus_multimodal_loss_mean=float((ef - em).mean()),
                mixture_worse_fraction=float((ef > em).mean()),
            )
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dvm.yaml")
    args = parser.parse_args()
    cfg = read_config(args.config, experiment="fug_frozen")
    diagnostic = cfg["diagnostics"]
    if diagnostic["atol"] < 0 or diagnostic["rtol"] < 0:
        raise ValueError("诊断容差必须非负。")
    out = new_output_dir(diagnostic["output"])
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    pl.seed_everything(cfg["evaluation"]["seed"], workers=True)
    meta = load_metadata(cfg["data"]["root"])
    tip_path = cfg["experiments"]["pretrained_checkpoint"]
    fug_path = cfg["evaluation"]["checkpoint"]
    tip = load_model(tip_path, cfg, meta).eval()
    fug = load_model(fug_path, cfg, meta).eval()
    if tip.cfg["method"] != "tip" or fug.cfg["method"] != "gated":
        raise ValueError("需要原 TIP checkpoint 和 FUG checkpoint。")

    # state_dict 含参数及 BN buffer；比较整个原 TIP，不仅仅比较编码器。
    tip_state, fug_state = tip.state_dict(), fug.state_dict()
    missing = [k for k in tip_state if k not in fug_state]
    changed = [k for k, v in tip_state.items() if k in fug_state and not torch.equal(v, fug_state[k])]
    check = {
        "saved_freeze_pretrained": fug.cfg["gate"].get("freeze_pretrained", False),
        "saved_init_checkpoint": fug.cfg.get("init_checkpoint"),
        "tip_tensors_compared": len(tip_state),
        "missing_tip_tensors": missing,
        "changed_tip_tensors": changed,
        "tip_state_exactly_equal": not missing and not changed,
        "categorical_probabilities_allclose": True,
        "numerical_predictions_allclose": True,
        "categorical_probability_max_abs_difference": 0.0,
        "numerical_max_abs_difference": 0.0,
    }
    del tip_state, fug_state
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tip.to(device)
    fug.to(device)
    ds = DVMDataset(cfg, cfg["evaluation"]["split"], evaluation=True)
    loader = DVMDataModule(cfg).loader(ds)
    predictions = {k: [] for k in ("tip_direct", "tabular", "multimodal", "mixture")}
    errors = {k: [] for k in ("tabular", "multimodal", "mixture")}
    weights, learned_weights = [], []
    fixed = fug.cfg["gate"]["fixed_weight"]
    with torch.inference_mode():
        for batch in loader:
            image, values, missing_mask = (batch[k].to(device) for k in ("image", "input", "missing"))
            target = batch["target"].to(device)
            tab, multi, logits = fug.experts(image, values, missing_mask)
            mixed = fug.combine(tab, multi, logits)
            direct = tip(image, values, missing_mask)
            outputs = dict(tip_direct=direct, tabular=tab, multimodal=multi, mixture=mixed)
            for key, value in outputs.items():
                predictions[key].append(decode(value, meta, cfg["evaluation"]["categorical_decoding"]))
            for key in errors:
                errors[key].append(cell_errors(outputs[key], target, fug.encoder_tabular.cat_offsets).cpu().numpy())
            w = logits.sigmoid()
            learned_weights.append(w.cpu().numpy())
            weights.append((torch.full_like(w, fixed) if fixed is not None else w).cpu().numpy())
            for a, b, key, maxkey in (
                (direct[0].softmax(-1), multi[0].softmax(-1), "categorical_probabilities_allclose", "categorical_probability_max_abs_difference"),
                (direct[1], multi[1], "numerical_predictions_allclose", "numerical_max_abs_difference"),
            ):
                check[key] &= torch.allclose(a, b, rtol=diagnostic["rtol"], atol=diagnostic["atol"])
                check[maxkey] = max(check[maxkey], float((a - b).abs().max()))
    predictions = {k: np.concatenate(v) for k, v in predictions.items()}
    errors = {k: np.concatenate(v) for k, v in errors.items()}
    weights, learned_weights = np.concatenate(weights), np.concatenate(learned_weights)
    check["fixed_tip_verified"] = bool(
        check["saved_freeze_pretrained"] and check["tip_state_exactly_equal"]
        and check["categorical_probabilities_allclose"] and check["numerical_predictions_allclose"]
    )
    scores = {k: metrics(v, ds.x, ds.fixed_mask, meta) for k, v in predictions.items()}
    rows = gate_statistics(weights, errors, ds.fixed_mask, meta, fug.cfg["gate"]["temperature"])
    report = {
        "consistency": check, "metrics": scores, "gate_statistics": rows,
        "tip_checkpoint": tip_path, "fug_checkpoint": fug_path,
        "evaluation": cfg["evaluation"], "diagnostics": diagnostic, "protocol": meta["protocol"],
        "achieved_mask_rate": float(ds.fixed_mask.sum() / ds.observed.sum()),
        "fixed_weight": fixed, "device": str(device),
        "status": "read-only diagnostic; expert superiority uses ground truth only for offline analysis",
    }
    (out / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    pd.DataFrame(rows).to_csv(out / "gate_by_field.csv", index=False)
    np.savez_compressed(
        out / "predictions.npz", **predictions, multimodal_weights=weights,
        learned_multimodal_weights=learned_weights, targets=ds.x, mask=ds.fixed_mask,
        sample_ids=np.array(ds.ids), **{k + "_cell_errors": v for k, v in errors.items()},
    )
    summary = [{"model": k, **(v["categorical_macro_over_fields"] or {}),
                **(v["numerical_macro_standardized"] or {})} for k, v in scores.items()]
    print(json.dumps(check, indent=2))
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"诊断输出: {out}")
    if not check["fixed_tip_verified"]:
        print("一致性检查未通过：先检查保存的冻结配置、权重来源及 changed_tip_tensors，暂不归因于门控。")


if __name__ == "__main__":
    main()
