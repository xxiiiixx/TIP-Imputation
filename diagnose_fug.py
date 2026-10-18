"""固定评测 Mask，比较两个专家与最终融合，并保存逐字段系数及误差分析。"""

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
    else:
        labels = torch.stack([
            cat[:, j, off:off + k].argmax(-1)
            for j, (off, k) in enumerate(zip(offsets, meta["cardinalities"]))
        ], 1)
    return torch.cat([labels, num.squeeze(-1)], 1).cpu().numpy()


def gate_statistics(beta, errors, predictions, truth, mask, meta):
    """只在被评测 Mask 遮盖的单元汇总；beta 为表格方向系数，不是多模态概率。"""
    rows = []
    nc = len(meta["categorical"])
    for j, field in enumerate(meta["categorical"] + meta["numerical"]):
        valid = mask[:, j]
        row = {"field": field, "n": int(valid.sum()),
               "loss_type": "NLL" if j < nc else "standardized_squared_error"}
        if valid.any():
            w = beta[valid, j]
            et, em, ef = (errors[k][valid, j] for k in ("tabular", "multimodal", "mixture"))
            better_t, better_m = et < em, em < et
            row.update(
                beta_mean=float(w.mean()), beta_p10=float(np.quantile(w, .1)),
                beta_median=float(np.median(w)), beta_p90=float(np.quantile(w, .9)),
                beta_negative_fraction=float((w < 0).mean()),
                beta_above_one_fraction=float((w > 1).mean()),
                tabular_better_fraction=float(better_t.mean()),
                beta_when_tabular_better=float(w[better_t].mean()) if better_t.any() else None,
                beta_when_multimodal_better=float(w[better_m].mean()) if better_m.any() else None,
                mixture_minus_multimodal_loss_mean=float((ef - em).mean()),
                mixture_worse_fraction=float((ef > em).mean()),
            )
            if j >= nc:
                rt = predictions["tabular"][valid, j] - truth[valid, j]
                rm = predictions["multimodal"][valid, j] - truth[valid, j]
                row["same_side_error_fraction"] = float((rt * rm > 0).mean())
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dvm.yaml")
    args = parser.parse_args()
    cfg = read_config(args.config, experiment="fug_frozen")
    out = new_output_dir(cfg["diagnostics"]["output"])
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    pl.seed_everything(cfg["evaluation"]["seed"], workers=True)
    meta = load_metadata(cfg["data"]["root"])
    tip_path = cfg["experiments"]["pretrained_checkpoint"]
    fug_path = cfg["evaluation"]["checkpoint"]
    tip = load_model(tip_path, cfg, meta).eval()
    fug = load_model(fug_path, cfg, meta).eval()
    # 权重/BN buffer 的精确比较与浮点前向差异分别记录，避免混为一项结论。
    tip_state, fug_state = tip.state_dict(), fug.state_dict()
    consistency = {
        "tip_tensors_compared": len(tip_state),
        "changed_tip_tensors": [k for k, v in tip_state.items() if not torch.equal(v, fug_state[k])],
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
    coefficients = []
    with torch.inference_mode():
        for batch in loader:
            image, values, missing = (batch[k].to(device) for k in ("image", "input", "missing"))
            a, b, beta = fug.experts(image, values, missing)
            direct = tip(image, values, missing)
            outputs = dict(tip_direct=direct, tabular=a, multimodal=b, mixture=fug.combine(a, b, beta))
            for key, value in outputs.items():
                predictions[key].append(decode(value, meta, cfg["evaluation"]["categorical_decoding"]))
            for key in errors:
                errors[key].append(cell_errors(outputs[key], batch["target"].to(device),
                                               fug.encoder_tabular.cat_offsets).cpu().numpy())
            coefficients.append(beta.cpu().numpy())
            for x, y, key in (
                (direct[0].softmax(-1), b[0].softmax(-1), "categorical_probability_max_abs_difference"),
                (direct[1], b[1], "numerical_max_abs_difference"),
            ):
                consistency[key] = max(consistency[key], float((x - y).abs().max()))
    predictions = {k: np.concatenate(v) for k, v in predictions.items()}
    errors = {k: np.concatenate(v) for k, v in errors.items()}
    beta = np.concatenate(coefficients)
    scores = {k: metrics(v, ds.x, ds.fixed_mask, meta) for k, v in predictions.items()}
    rows = gate_statistics(beta, errors, predictions, ds.x, ds.fixed_mask, meta)
    report = dict(consistency=consistency, metrics=scores, gate_statistics=rows,
                  tip_checkpoint=tip_path, fug_checkpoint=fug_path, evaluation=cfg["evaluation"],
                  protocol=meta["protocol"], beta_max=fug.cfg["gate"]["beta_max"],
                  achieved_mask_rate=float(ds.fixed_mask.sum() / ds.observed.sum()))
    (out / "diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    pd.DataFrame(rows).to_csv(out / "gate_by_field.csv", index=False)
    np.savez_compressed(out / "predictions.npz", **predictions, beta=beta,
                        targets=ds.x, mask=ds.fixed_mask, sample_ids=np.array(ds.ids),
                        **{k + "_cell_errors": v for k, v in errors.items()})
    summary = [{"model": k, **(v["categorical_macro_over_fields"] or {}),
                **(v["numerical_macro_standardized"] or {})} for k, v in scores.items()]
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    lines = ["# FUG 分专家分析", "", f"协议：{meta['protocol']}；split={cfg['evaluation']['split']}；"
             f"mask_rate={cfg['evaluation']['mask_rate']}；seed={cfg['evaluation']['seed']}。", "",
             "| 预测 | Accuracy | Macro-F1 | 标准化 MAE | 标准化 RMSE |",
             "|---|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['model']} | {row.get('accuracy', float('nan')):.6f} | "
                     f"{row.get('macro_f1', float('nan')):.6f} | "
                     f"{row.get('standardized_mae', float('nan')):.6f} | "
                     f"{row.get('standardized_rmse', float('nan')):.6f} |")
    lines += ["", "beta=0 为 TIP，beta=1 为表格专家；负值或大于 1 表示外推。",
              "gate_by_field.csv 中 loss 差值 <0 表示融合优于多模态专家；same_side_error_fraction 表示数值误差同号比例。",
              "权重变化列表与前向最大绝对差保存在 diagnostics.json；样本、Mask、预测及系数保存在 predictions.npz。"]
    (out / "analysis.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(consistency, indent=2))
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"诊断输出: {out}")


if __name__ == "__main__":
    main()
