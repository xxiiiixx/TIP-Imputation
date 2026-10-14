"""对准备好的一个 split 填补自然缺失，保留全部已观测单元。"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import read_config, load_model
from data.dvm import DVMDataset, DVMDataModule, load_metadata


def main():
    """填补自然缺失并恢复原单位；保留已观测值，另存填补位置 mask。"""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dvm.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    c = read_config(a.config, a.set)
    c["evaluation"].update(mask_rate=0.0, mechanism="mcar", image="normal")
    meta = load_metadata(c["data"]["root"])
    ds = DVMDataset(c, c["evaluation"]["split"], evaluation=True)
    model = load_model(a.checkpoint, c, meta).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    output = ds.x.copy()
    offsets = np.cumsum([0] + meta["cardinalities"][:-1])
    nc = len(offsets)
    with torch.no_grad():
        for b in DVMDataModule(c).loader(ds):
            cat, num = model(b["image"].to(device), b["input"].to(device), b["missing"].to(device))
            cats = torch.stack(
                [
                    cat[:, j, off : off + k].argmax(-1)
                    for j, (off, k) in enumerate(zip(offsets, meta["cardinalities"]))
                ],
                1,
            )
            pred = torch.cat([cats, num.squeeze(-1)], 1).cpu().numpy()
            ids = b["index"].numpy()
            output[ids] = np.where(ds.observed[ids], ds.x[ids], pred)
    frame = pd.DataFrame({"sample_id": ds.ids})
    for j, name in enumerate(meta["categorical"]):
        values = output[:, j].astype(int)
        frame[name] = (
            [meta["categories"][name][i] for i in values] if "categories" in meta else values
        )
    for j, name in enumerate(meta["numerical"]):
        frame[name] = output[:, nc + j] * meta["std"][j] + meta["mean"][j]
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    np.save(path.with_suffix(".filled_mask.npy"), ~ds.observed)
    print(
        json.dumps(
            {
                "output": str(path),
                "filled": int((~ds.observed).sum()),
                "category_decoding": "legal",
                "numeric_units": meta["numeric_units"],
            }
        )
    )


if __name__ == "__main__":
    main()
