"""Masked-cell evaluation; each field retains its own units and coverage."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import pytorch_lightning as pl
from sklearn.metrics import accuracy_score, f1_score
from common import read_config, load_model
from data.dvm import DVMDataset, DVMDataModule, load_metadata, read_split


def metrics(pred, truth, mask, meta):
    """pred/truth/mask [N,F] → 每字段指标字典，仅计算 mask=True 的位置。

    数值乘训练 std 回到原单位；跨数值字段只汇总标准化误差，不混合不同物理量纲。
    类别单独报告 Accuracy/Macro-F1；没有评测单元的字段只报告 n=0。"""
    result = {"categorical": {}, "numerical": {}}
    nc = len(meta["categorical"])
    for j, name in enumerate(meta["categorical"] + meta["numerical"]):
        m = mask[:, j]
        n = int(m.sum())
        row = {"n": n}
        if n:
            y, p = truth[m, j], pred[m, j]
            if j < nc:
                row.update(
                    accuracy=float(accuracy_score(y, p)),
                    macro_f1=float(f1_score(y, p, average="macro", zero_division=0)),
                )
            else:
                error = p - y
                scale = meta["std"][j - nc]
                row.update(
                    mae=float(np.abs(error).mean() * scale),
                    rmse=float(np.sqrt(np.mean(error**2)) * scale),
                    standardized_mae=float(np.abs(error).mean()),
                    standardized_rmse=float(np.sqrt(np.mean(error**2))),
                    units=meta["numeric_units"],
                )
        result["categorical" if j < nc else "numerical"][name] = row
    result["categorical_macro_over_fields"] = (
        {
            k: float(np.mean([r[k] for r in result["categorical"].values() if r["n"]]))
            for k in ["accuracy", "macro_f1"]
        }
        if mask[:, :nc].any()
        else None
    )
    result["numerical_macro_standardized"] = (
        {
            k: float(np.mean([r[k] for r in result["numerical"].values() if r["n"]]))
            for k in ["standardized_mae", "standardized_rmse"]
        }
        if mask[:, nc:].any()
        else None
    )
    return result


def main():
    """
    执行固定 Masked-cell 评测并导出指标与预测结果。

    Notes:
        baseline 仅从训练集统计均值/众数，避免使用评测集信息造成数据泄漏。
        模型评测固定使用数据集提供的 fixed_mask，确保不同模型之间采用一致的评测单元。
    """

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dvm.yaml")
    p.add_argument("--checkpoint")
    p.add_argument("--baseline", choices=["mean_mode"])
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()

    cfg = read_config(a.config, a.set)
    pl.seed_everything(cfg["evaluation"]["seed"], workers=True)

    meta = load_metadata(cfg["data"]["root"])
    nc = len(meta["categorical"])

    # evaluation=True 保证数据集使用固定评测协议，而不是动态生成缺失掩码。
    ds = DVMDataset(cfg, cfg["evaluation"]["split"], evaluation=True)
    dm = DVMDataModule(cfg)
    loader = dm.loader(ds)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()

    if a.baseline:
        # 基线统计严格来自 train split，避免将评测集分布泄漏到基线预测中。
        train, obs, _ = read_split(cfg["data"]["root"], "train")
        row = [
            np.bincount(train[obs[:, j], j].astype(int), minlength=k).argmax()
            for j, k in enumerate(meta["cardinalities"])
        ]
        row += [float(train[obs[:, j], j].mean()) for j in range(nc, train.shape[1])]

        # 常数基线对所有评测样本输出相同的字段级预测。
        pred = np.tile(row, (len(ds), 1))
        params = 0
    else:
        if not a.checkpoint:
            p.error("--checkpoint or --baseline is required")

        model = load_model(a.checkpoint, cfg, meta).to(device).eval()
        params = sum(p.numel() for p in model.parameters())
        predictions = []

        with torch.no_grad():
            for b in loader:
                cat, num = model(
                    b["image"].to(device), b["input"].to(device), b["missing"].to(device)
                )

                # 全局分类头将所有类别拼接在同一维度，需要通过 offsets 映射回字段内类别索引。
                offsets = np.cumsum([0] + meta["cardinalities"][:-1])
                if cfg["evaluation"]["categorical_decoding"] == "global":
                    catpred = cat.argmax(-1) - torch.as_tensor(offsets, device=device)
                else:
                     # 字段独立分类头直接在各字段对应的类别区间内取最大概率。
                    catpred = torch.stack(
                        [
                            cat[:, j, off : off + k].argmax(-1)
                            for j, (off, k) in enumerate(zip(offsets, meta["cardinalities"]))
                        ],
                        1,
                    )

                # 拼接类别与数值预测，并移回 CPU，避免长期占用 GPU 内存。    
                predictions.append(torch.cat([catpred, num.squeeze(-1)], 1).cpu().numpy())
        pred = np.concatenate(predictions)

    result = metrics(pred, ds.x, ds.fixed_mask, meta)
    result.update(
        protocol=meta["protocol"],
        evaluation=cfg["evaluation"],
        checkpoint=a.checkpoint,
        baseline=a.baseline,
        achieved_mask_rate=float(ds.fixed_mask.sum() / ds.observed.sum()),
        seconds=time.perf_counter() - start,
        parameters=params,
        device=str(device),
        status="measured on provided dataset; consult protocol",
    )

    path = Path(cfg["evaluation"]["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    np.savez_compressed(
        path.with_suffix(".npz"),
        predictions=pred,
        targets=ds.x,
        mask=ds.fixed_mask,
        sample_ids=np.array(ds.ids),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
