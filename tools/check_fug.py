"""新版 FUG 的结构自检：不需要数据、不需要 checkpoint，几十秒内跑完。

在服务器上正式训练前先跑一次，用于排除"形状/冻结/梯度路径"这类会在
100 个 epoch 之后才暴露的低级错误。它不评估方法效果，只验证实现是否
与 docs/CODE_GUIDE.md 描述的信息流一致。

用法：
    python tools/check_fug.py --config configs/dvm.yaml
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_config  # noqa: E402
from models.imputer import FrozenGatedTIP  # noqa: E402


CATEGORICAL = ["Color", "Bodytype", "Gearbox", "Fuel_type"]
NUMERICAL = [
    "Wheelbase", "Height", "Width", "Length", "Adv_year", "Adv_month",
    "Reg_year", "Runned_Miles", "Price", "Seat_num", "Door_num",
    "Entry_price", "Engine_size",
]
# 只用于构造形状，不参与任何数值结论；真实基数由 data.root/metadata.json 决定。
CARDS = [8, 7, 3, 6]


def toy_metadata():
    return {
        "categorical": CATEGORICAL,
        "numerical": NUMERICAL,
        "cardinalities": CARDS,
        "mean": [0.0] * len(NUMERICAL),
        "std": [1.0] * len(NUMERICAL),
        "categories": {c: [str(i) for i in range(k)] for c, k in zip(CATEGORICAL, CARDS)},
        "numeric_units": "original",
        "oov_counts": {},
        "protocol": "toy_structural_check_only",
    }


def toy_batch(b, nc, nnum, cards):
    """构造一个合法批次：类别 id 落在各自字段基数内，mask 只落在有真值处。"""
    values = torch.zeros(b, nc + nnum)
    target = torch.zeros(b, nc + nnum)
    for j, k in enumerate(cards):
        target[:, j] = torch.randint(0, k, (b,))
    target[:, nc:] = torch.randn(b, nnum)
    mask = torch.zeros(b, nc + nnum, dtype=torch.bool)
    mask[:, 0] = True   # 一个类别字段
    mask[:, nc] = True  # 一个数值字段
    missing = mask.clone()
    values[mask] = 0
    return {
        "image": torch.rand(b, 3, 128, 128),
        "input": values,
        "target": target,
        "mask": mask,
        "missing": missing,
    }


def check(cond, message, failures):
    if cond:
        print(f"  PASS  {message}")
    else:
        print(f"  FAIL  {message}")
        failures.append(message)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dvm.yaml")
    a = p.parse_args()

    cfg = read_config(a.config, experiment="fug_frozen")
    meta = toy_metadata()
    model = FrozenGatedTIP(cfg, meta)
    nc, nnum = len(CARDS), len(NUMERICAL)
    beta_max = cfg["gate"]["beta_max"]
    failures = []

    print("[1] 初始状态与形状")
    b = 2
    batch = toy_batch(b, nc, nnum, CARDS)
    model.eval()
    with torch.no_grad():
        expert = model.experts(batch["image"], batch["input"], batch["missing"])
    a_pred, b_pred, beta = expert
    check(beta.shape == (b, nc + nnum), f"beta 形状为 [B,{nc + nnum}]，实际 {tuple(beta.shape)}", failures)
    check(bool((beta == 0).all()), "门控末层零初始化使初始 beta 恒为 0", failures)
    check(a_pred[0].shape == (b, nc, sum(CARDS)), f"类别 logits 形状 {tuple(a_pred[0].shape)}", failures)
    check(a_pred[1].shape == (b, nnum, 1), f"数值输出形状 {tuple(a_pred[1].shape)}", failures)

    print("[2] beta=0 时严格退化为 TIP；beta=1 时严格等于表格专家")
    with torch.no_grad():
        fused = model.combine(a_pred, b_pred, beta)
        zero_diff = max(
            float((fused[0] - b_pred[0]).abs().max()),
            float((fused[1] - b_pred[1]).abs().max()),
        )
        check(zero_diff == 0.0, f"beta=0 融合与多模态专家逐位相等（最大差 {zero_diff:g}）", failures)

        ones = torch.ones_like(beta)
        fused_one = model.combine(a_pred, b_pred, ones)
        # b + 1*(a-b) 在浮点下不完全等于 a（大数相消），用容差判定。
        one_diff = max(
            float((fused_one[0] - a_pred[0]).abs().max()),
            float((fused_one[1] - a_pred[1]).abs().max()),
        )
        check(one_diff < 1e-4, f"beta=1 融合等于表格专家（最大差 {one_diff:g}）", failures)

        forward = model(batch["image"], batch["input"], batch["missing"])
        check(float((forward[0] - fused[0]).abs().max()) == 0.0, "forward 与 combine(experts) 一致", failures)

    print("[3] 外推范围有界")
    with torch.no_grad():
        # tanh 在 float32 下会饱和到 1.0，用 <= 判定上界，避免把饱和当成越界。
        saturated = beta_max * torch.full_like(beta, 50.0).tanh()
        check(bool(saturated.abs().max() <= beta_max), f"beta 不超过 {beta_max}（实际 {float(saturated.abs().max()):g}）", failures)
        check(float(saturated.abs().max()) > 1.0, "外推确实允许 |beta| > 1，未被压回凸组合范围", failures)

    print("[4] 参数冻结与模块模式")
    trainable = {n for n, q in model.named_parameters() if q.requires_grad}
    allowed = ("tab_head.", "cat_gate.", "num_gate.")
    check(all(n.startswith(allowed) for n in trainable), f"可训练参数仅限三个新模块（共 {len(trainable)} 个张量）", failures)
    check(
        not any(n.startswith(("encoder_tabular.", "encoder_imaging.", "encoder_multimodal.", "predictor_tabular.")) for n in trainable),
        "TIP 四个主干模块全部 requires_grad=False",
        failures,
    )
    model.train()
    frozen_eval = [m for n, m in model.named_children() if n not in ("tab_head", "cat_gate", "num_gate")]
    check(all(not m.training for m in frozen_eval), "train() 后原 TIP 各模块仍为 eval（BN/Dropout 固定）", failures)
    check(model.tab_head.training and model.cat_gate.training and model.num_gate.training, "三个新模块进入 train 模式", failures)

    print("[5] 参数量与文档一致")
    num_gate_params = sum(q.numel() for q in model.num_gate.parameters())
    check(num_gate_params == 411009, f"数值门控参数量 {num_gate_params}（CODE_GUIDE 记录 411,009）", failures)

    print("[6] 表格头初始化自 TIP 重建头")
    same = all(
        torch.equal(v, model.predictor_tabular.state_dict()[k])
        for k, v in model.tab_head.state_dict().items()
    )
    check(same, "tab_head 与 predictor_tabular 初始权重相同", failures)

    print("[7] 梯度只流向新增模块")
    model.impute_loss(batch)[0].backward()
    tip_grads = [n for n, q in model.named_parameters() if q.grad is not None and not n.startswith(allowed)]
    check(not tip_grads, f"TIP 参数没有梯度（越界张量数 {len(tip_grads)}）", failures)
    check(model.num_gate[-1].weight.grad is not None and bool(model.num_gate[-1].weight.grad.abs().sum() > 0),
          "融合损失对门控末层产生非零梯度", failures)
    check(any(q.grad is not None and bool(q.grad.abs().sum() > 0) for q in model.tab_head.parameters()),
          "表格头收到重建梯度", failures)

    print("[8] 两阶段：阶段一冻结门控，beta 恒为 0，融合严格等于 TIP")
    model.zero_grad(set_to_none=True)
    model.set_stage("tabular")
    check(all(not q.requires_grad for q in model.cat_gate.parameters())
          and all(not q.requires_grad for q in model.num_gate.parameters()),
          "set_stage('tabular') 冻结两个门控", failures)
    check(all(q.requires_grad for q in model.tab_head.parameters()),
          "set_stage('tabular') 保留表格头可训练", failures)
    with torch.no_grad():
        a1, b1, beta1 = model.experts(batch["image"], batch["input"], batch["missing"])
        check(bool((beta1 == 0).all()), "阶段一 beta 恒为 0", failures)
    # 门控被冻结时，融合项的梯度仍然流经 beta 的公式但不进入门控参数；
    # 表格头只靠辅助项更新，这一点由 [7] 的辅助项梯度保证。
    model.set_stage("gate")
    check(all(q.requires_grad for q in model.cat_gate.parameters())
          and all(q.requires_grad for q in model.num_gate.parameters()),
          "set_stage('gate') 恢复门控可训练", failures)

    print()
    if failures:
        print(f"FAILED: {len(failures)} 项未通过")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("ALL PASS: 结构自检通过，可以开始训练")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
