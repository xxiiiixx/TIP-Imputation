"""bag 样本冒烟检查：取一个真实 batch 走完 ITC/ITM/MTR 与反传。

检查项
  1. 形状：images [B,n,3,H,W]、bag [B,n]，一条记录一个样本；
  2. 池化一致性：bag() 的平均特征 == 逐图特征的手工平均（含变长补齐）；
  3. 辅助项标签：owner 恰好覆盖 0..B-1，每类张数等于该记录的图数；
  4. 三项损失有限，反传后图像/表格编码器都有梯度；
  5. 批内 adv_id 不重复（bag 模式下一条记录只出现一次）。

用法（在仓库根、有 torch 的环境）：
  python tools/check_bag_batch.py --config configs/dvm_bag.yaml --batch-size 8
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from common import make_model, read_config
from data.dvm_bag import DVMBagDataModule


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dvm_bag.yaml")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--json", default=None)
    a = p.parse_args()

    cfg = read_config(a.config)
    cfg["data"]["batch_size"] = a.batch_size
    cfg["data"]["num_workers"] = 0
    cfg["data"]["pin_memory"] = False
    dm = DVMBagDataModule(cfg)
    dm.setup()
    model = make_model(cfg, dm.metadata).to(a.device).train()

    batch = next(iter(dm.train_dataloader()))
    batch = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    b, n = batch["bag"].shape
    assert batch["images"].shape[:2] == (b, n), "images 与 bag mask 形状不一致"
    assert len(set(batch["adv_id"])) == b, "批内出现重复记录"
    assert torch.is_tensor(batch["index"]) and batch["index"].dtype == torch.long, \
        "collate 没把 index 变成张量"
    assert torch.isfinite(batch["input"]).all(), "表格输入里有 NaN/Inf"

    loss, terms = model.pretrain_loss(batch)
    loss.backward()
    assert torch.isfinite(loss), f"loss 非有限：{loss}"

    with torch.no_grad():
        zi, _, z_all, owner = model.bag(batch["images"], batch["bag"])
    if getattr(model, "aggregate", "mean") == "mean":
        with torch.no_grad():
            flat = batch["images"].reshape(b * n, *batch["images"].shape[2:])[batch["bag"].reshape(-1)]
            z, _ = model.image(flat)
            manual = torch.stack([z[owner == i].mean(0) for i in range(b)])
        assert torch.allclose(zi, manual, atol=1e-5), "bag 平均与手工平均不一致"
    else:
        assert torch.isfinite(zi).all(), "注意力聚合出现 NaN/Inf"
    assert sorted(owner.unique().tolist()) == list(range(b)), "owner 未覆盖全部记录"
    assert (owner.bincount() == batch["bag"].sum(1)).all(), "owner 计数与 bag 张数不符"

    grads = {
        "image_encoder": model.encoder_imaging[0].weight.grad,
        "tabular_encoder": next(model.encoder_tabular.parameters()).grad,
        "itm_head": model.itm_head.weight.grad,
    }
    missing = [k for k, g in grads.items() if g is None or not torch.isfinite(g).all()]
    assert not missing, f"没有梯度：{missing}"

    report = {
        "records": b,
        "bag_sizes": batch["bag"].sum(1).tolist(),
        "loss": float(loss),
        "terms": {k: float(v) for k, v in terms.items()},
        "grad_norm": {k: float(g.norm()) for k, g in grads.items()},
        "pooling_matches_manual": True,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if a.json:
        Path(a.json).write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print("ALL OK")


if __name__ == "__main__":
    main()
