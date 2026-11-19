"""Masked-cell evaluation; each field retains its own units and coverage."""

import argparse
import json
import time
import numpy as np
import torch
import yaml
import pytorch_lightning as pl
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tipbag_eval import predict_batch, sample_binding, sample_mode
from common import EXPERIMENTS, experiment_config, load_model, new_output_dir
from data.dvm import load_metadata, read_split
from eval_metrics import continuous_aggregates
from data.tipbag_data import TIPBagDataset, collate_bags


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
    pooled = continuous_aggregates(
        {n: r["standardized_rmse"] for n, r in result["numerical"].items() if r["n"]},
        {n: r["n"] for n, r in result["numerical"].items() if r["n"]},
    )
    result["numerical_paper_standardized"] = (
        {"standardized_rmse": pooled["paper"], "fields": pooled["fields"]}
        if pooled["paper"] is not None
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
    result["numerical_micro_pooled"] = (
        {"standardized_rmse": pooled["micro"], "n": pooled["n"], "fields": pooled["fields"]}
        if pooled["micro"] is not None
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
    p.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    p.add_argument("--mask-rate", type=float, help="覆盖 config 里的 evaluation.mask_rate")
    p.add_argument(
        "--mechanism",
        choices=("mcar", "mar", "mnar", "column", "paper"),
        help="覆盖缺失机制；对齐论文用 mcar（= 官方 RVM，逐 cell 无放回）。paper 是本项目旧口径（类别整列遮、连续按 σ 遮），只为复跑归档结果",
    )
    p.add_argument("--split", help="覆盖评测 split（val/test）")
    p.add_argument("--checkpoint", help="覆盖 experiments.pretrained_checkpoint，用于同协议比两个模型")
    p.add_argument("--output", help="覆盖输出目录（必须是尚不存在的路径）")
    p.add_argument(
        "--sample",
        choices=("all", "first", "random"),
        help="覆盖 data.sample：bag 里装几张图。first 与 1:1 基线同一张首图；random 在评测时固定用首图",
    )
    p.add_argument(
        "--image",
        choices=("normal", "zero"),
        help="覆盖 evaluation.image：zero 把图置零，用来量图像对某个字段到底贡献多少",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        help="覆盖 data.num_workers；共享机器上 /dev/shm 紧张时调小",
    )
    a = p.parse_args()

    cfg = experiment_config(a.config, a.experiment)
    ev = cfg["evaluation"]
    # 命令行覆盖要在解析 checkpoint/baseline 之前生效，否则校验会用回配置里的旧值。
    if a.mask_rate is not None:
        ev["mask_rate"] = a.mask_rate
    if a.mechanism is not None:
        ev["mechanism"] = a.mechanism
    if a.split is not None:
        ev["split"] = a.split
    if a.checkpoint is not None:
        ev["checkpoint"] = a.checkpoint
    if a.output is not None:
        ev["output"] = a.output
    # data.sample 决定 bag 里装几张图；不同档位的 checkpoint 必须用自己的档来评，
    # 否则 first 档的模型会在评测时看到全部图，两臂就不可比了。
    if a.sample is not None:
        cfg["data"]["sample"] = a.sample
    cfg["data"]["sample"] = sample_mode(cfg["data"]["sample"])
    if a.image is not None:
        ev["image"] = a.image
    if a.num_workers is not None:
        cfg["data"]["num_workers"] = a.num_workers
    checkpoint, baseline = ev["checkpoint"], ev["baseline"]
    if baseline not in (None, "mean_mode") or bool(checkpoint) == bool(baseline):
        p.error("在配置中设置 checkpoint 或 baseline=mean_mode，二者只能选一个。")
    pl.seed_everything(cfg["evaluation"]["seed"], workers=True)

    meta = load_metadata(cfg["data"]["root"])
    nc = len(meta["categorical"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 先建模型、校验档位，再占输出目录：校验失败不该留下一个不能复用的目录。
    model, trained_sample = None, None
    if not baseline:
        model = load_model(checkpoint, cfg, meta).to(device).eval()
        saved = getattr(model, "hparams", None)
        saved_cfg = saved.get("cfg") if hasattr(saved, "get") else None
        if saved_cfg:
            trained_sample = saved_cfg.get("data", {}).get("sample")
        mismatch = sample_binding(trained_sample, cfg["data"]["sample"])
        if mismatch:
            print(f"[note] {mismatch}")

    # output 现在表示独占目录；在推理前创建，已有目录直接报错。
    out = new_output_dir(ev["output"])
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


    # 评测只有一种粒度：一条记录一个样本（bag）。旧 checkpoint 是 TIP（只认单图），
    # 这类模型由 predict_batch 取每袋首图——在同一产物内与提交前的 row 路径逐位相同；
    # mask 按 manifest 行抽：换产物后行池不同，记录集一致但抽到的格子不同。
    split = cfg["evaluation"]["split"]
    ds = TIPBagDataset(cfg, split, evaluation=True)
    truth, eval_mask, observed = ds.record_x, ds.record_mask, ds.record_observed
    loader = DataLoader(
        ds,
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
        collate_fn=collate_bags,
    )

    start = time.perf_counter()

    if baseline:
        # 基线统计严格来自 train split，避免将评测集分布泄漏到基线预测中；
        # 多图产物上同一记录有多行，先按 adv_id 去重，否则图多的记录权重更高。
        train, obs, manifest = read_split(cfg["data"]["root"], "train")
        if "adv_id" in manifest.columns:
            keep = ~manifest["adv_id"].duplicated().to_numpy()
            train, obs = train[keep], obs[keep]
        row = [
            np.bincount(train[obs[:, j], j].astype(int), minlength=k).argmax()
            for j, k in enumerate(meta["cardinalities"])
        ]
        row += [float(train[obs[:, j], j].mean()) for j in range(nc, train.shape[1])]

        # 常数基线对所有评测样本输出相同的字段级预测。
        pred = np.tile(row, (len(ds), 1))
        params = 0
    else:
        params = sum(p.numel() for p in model.parameters())
        predictions = []

        with torch.no_grad():
            for b in loader:
                cat, num = predict_batch(
                    model,
                    {k: b[k].to(device) for k in ("images", "bag", "input", "missing")},
                )

                # 全局分类头将所有类别拼接在同一维度，需要通过 offsets 映射回字段内类别索引。
                offsets = np.cumsum([0] + meta["cardinalities"][:-1])
                if cfg["evaluation"]["categorical_decoding"] == "global":
                    catpred = cat.argmax(-1) - torch.as_tensor(offsets, device=device)
                else:
                    # 在同一个共享分类输出中，仅搜索当前字段的合法类别区间。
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

    result = metrics(pred, truth, eval_mask, meta)
    result.update(
        protocol=meta["protocol"],
        evaluation=cfg["evaluation"],
        sample=cfg["data"]["sample"],
        # checkpoint 训练时的档位（旧产物无此键 → None）；事后据此判断两臂是否配对。
        checkpoint_sample=trained_sample,
        records=len(ds),
        rows=len(ds.x),
        checkpoint=checkpoint,
        baseline=baseline,
        achieved_mask_rate=float(eval_mask.sum() / observed.sum()),
        seconds=time.perf_counter() - start,
        parameters=params,
        device=str(device),
    )

    (out / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    np.savez_compressed(
        out / "predictions.npz",
        predictions=pred,
        targets=truth,
        mask=eval_mask,
        sample_ids=np.array(ds.ids),
        record_ids=np.array(ds.records),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


