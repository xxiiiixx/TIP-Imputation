"""Convert trusted official TIP3Loss weights to this project's inference/warm-start format.
This is NOT an optimizer/trainer resume conversion.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from common import read_config, make_model
from data.dvm import load_metadata


def convert_state(state):
    """映射官方 ResNet 与 lightly 投影头参数名；仅权重转换，不恢复官方优化器。"""
    converted = {}
    stages = {"conv1": "0", "bn1": "1", "layer1": "4", "layer2": "5", "layer3": "6", "layer4": "7"}
    for key, value in state.items():
        if key.startswith("encoder_imaging."):
            parts = key.split(".")
            parts[1] = stages[parts[1]]
            key = ".".join(parts)
        key = key.replace("projector_imaging.layers.", "projector_imaging.").replace(
            "projector_tabular.layers.", "projector_tabular."
        )
        converted[key] = value
    return converted


def main():
    """严格校验官方导出 schema 和全部参数，写成当前项目可用于推理/热启动的 checkpoint。"""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dvm.yaml")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    c = read_config(a.config, a.set)
    meta = load_metadata(c["data"]["root"])
    assert c["method"] == "tip" and c["stage"] == "pretrain"
    assert meta["protocol"] == "official_export_unverified_preprocessing", (
        "Use exact official-export schema for official weights."
    )
    state = torch.load(a.input, map_location="cpu", weights_only=False)["state_dict"]
    model = make_model(c, meta)
    model.load_state_dict(convert_state(state), strict=True)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": {"cfg": c, "metadata": meta},
            "source": "official TIP weights; optimizer NOT converted",
        },
        out,
    )
    print(
        json.dumps(
            {
                "output": str(out),
                "parameters_checked": len(model.state_dict()),
                "usage": "evaluate --checkpoint OR train init_checkpoint; NEVER resume",
            }
        )
    )


if __name__ == "__main__":
    main()
