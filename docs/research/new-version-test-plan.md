# 新版 FUG 的一次受控观测

**目的**：仓库里从来没有跑过新版（`fug_signed_v1`）的结果。`results/` 下只有旧版 `legacy_fug_frozen`，[docs/RESULTS.md](../RESULTS.md#L3) 也明确写着"当前 main 的 FUG 已改为分类型有界外推，以下数字属于旧版实验"。因此"新版会不会也退化"目前**没有答案**，只能测一次。

本文只给一份可执行清单：**在服务器上、用已有环境、按顺序跑完五步，得到五个可以直接读的数字**。不承诺结果，也不预判结论。

## 0. 前置检查（2 分钟，不需要数据）

```bash
cd <repo>
python -c "import torch, pytorch_lightning; print(torch.__version__, pytorch_lightning.__version__)"
python tools/check_fug.py --config configs/dvm.yaml
```

`check_fug.py` 用合成张量验证七件事：beta 形状与零初始化、beta=0 严格退化为 TIP、beta=1 严格等于表格专家、beta 有界且允许外推、TIP 四个主干 requires_grad=False 且保持 eval、数值门控参数量等于 411,009、梯度不流进 TIP。

**这一步失败就不要训练**——它抓的是"跑完 100 epoch 才发现形状错了"的那类问题。

注意：脚本用合成的 toy metadata（基数 `[8,7,3,6]`），只验形状与信息流，不验数值。真实基数来自 `data.root/metadata.json`。

## 1. 确认没有目录冲突

```bash
ls -d /backup01/caiwang/DVM/runs/fug_signed_v1 2>/dev/null && echo "已存在，必须改 YAML 输出目录"
```

`common.new_output_dir` 对**已存在目录（含空目录）直接报错**（[common.py](../../common.py#L42-L51)、[docs/EXPERIMENTS.md](../EXPERIMENTS.md#L9)）。这是设计而非缺陷，但要提前知道，否则第一步就会停在 `FileExistsError`。

## 2. 先跑两个不训练的参照

```bash
python evaluate.py --config configs/dvm.yaml --experiment mean
python evaluate.py --config configs/dvm.yaml --experiment tip_direct
```

这两个不训练，几分钟内出结果。它们的作用是**确认评测链路本身没问题**：如果 `tip_direct` 复现不出旧版记录的 0.891028 / 0.761260 / 0.197410 / 0.390584（[docs/RESULTS.md](../RESULTS.md#L20)），说明数据、checkpoint 或评测配置变了，后面的数字就不可比，必须先查清再往下走。

## 3. 训练新版（唯一耗时的一步）

```bash
python train.py --config configs/dvm.yaml --experiment fug_frozen
```

上限 100 epoch、早停 patience=10、监控 `val/mtr`（[configs/dvm.yaml](../../configs/dvm.yaml#L59-L72)）。训练期间只需盯一件事：**`val/mtr` 有没有低于 `tip_direct` 的对应值**。如果整条曲线都在 0.197 之上，早停救不回来，可以直接停止。

## 4. 评测与分专家诊断

```bash
python evaluate.py --config configs/dvm.yaml --experiment fug_frozen
python diagnose_fug.py --config configs/dvm.yaml
```

`diagnose_fug.py` 会输出四路预测（`tip_direct` / `tabular` / `multimodal` / `mixture`）的逐字段指标与 beta 分布，并且**同时列出 TIP 张量变化清单与前向最大差**（[diagnose_fug.py](../../diagnose_fug.py#L74-L82)）。后者很重要：旧版那个 `fixed_tip_verified: false` 的标注是"数值前向完全相等"这一过严判定造成的假警报（[docs/RESULTS.md](../RESULTS.md#L31)），新版报告里应该看到 `changed_tip_tensors` 为空、最大差在 1e-6 量级——若出现张量变化，那才是真的冻结失败。

## 5. 五个要读的数字

按这个顺序读，不要先看总体指标：

| 顺序 | 看什么 | 文件 | 判定 |
|---|---|---|---|
| 1 | `mixture` 的标准化 MAE / RMSE 相对 `multimodal` 的增减 | `summary.csv` | 主判据：是否复现旧版 +16.09% |
| 2 | 13 个数值字段是否**逐个**变差 | `metrics_by_field.csv` | 旧版是全变差；新版若只有部分变差，失效机制不同 |
| 3 | 类别字段 Accuracy / Macro-F1 的增减 | 同上 | 旧版是 +0.154pp / +0.038pp，看是否同量级 |
| 4 | beta 的均值、`beta_negative_fraction`、`beta_above_one_fraction`、`beta_when_tabular_better` | `gate_by_field.csv` | 若外推比例接近 0，说明门控几乎没离开 β=0，即"融合等于没发生" |
| 5 | `changed_tip_tensors` 是否为空、`numerical_max_abs_difference` 量级 | `diagnostics.json` | 确认冻结真的成立 |

**第 4 项最容易被忽略，但信息量最高**：如果 beta 的均值和分位数全部贴着 0，说明门控在 100 个 epoch 里没有学到东西，那"没退化"只是"没生效"，不能读成"新版解决了问题"。反过来，如果 beta 大面积落在负值或大于 1 的区域而指标仍然变差，那才是真正的失效信号。

## 5b. 判不动时补第六个数字：oracle beta 上界

如果第 4 项显示学到 beta ≈ 0，仅凭日志无法区分两种完全不同的原因：**（a）融合没有可挖的空间**，还是**（b）空间存在但门控没学到**。这两者的后续处理完全相反，必须分开。

```bash
python tools/oracle_beta.py --selftest          # 先跑数学自检，不需要数据
python tools/oracle_beta.py --config configs/dvm.yaml
```

脚本只做前向（不需要重新训练），逐字段给出最优 beta 与该 beta 下的损失。数值字段用闭式解 `beta* = -Σ(e·d)/Σ(d²)`（`e=b−y`、`d=a−b`），类别字段用网格扫描。

除最优 beta 外，脚本还回答两个"为什么"：

1. **数值字段的收益为什么这么小？** 输出 `error_corr`、`σa/σb`、`bias_b/σb`，以及 `theory_relative_change`——即误差无偏、联合高斯时凸组合的理论上界 `-(σb²−ρσaσb)² / (σb²(σa²+σb²−2ρσaσb))`。**观测降幅明显小于理论降幅**时，说明专家存在系数组合无法消除的系统偏差，而不是"误差相关度高"。
2. **类别字段的收益是不是温度效应？** 融合式在 a、b 方向接近时退化为 `(1+beta)·b`，等价于缩放 logit 尺度。脚本额外扫一遍纯温度缩放 `s∈[0.5,2.5]`，给出 `temperature_explains_ratio`（温度能复现多少比例的分组收益）与 `accuracy_change`（argmax 命中率变化）。**该比值接近 100% 而 Accuracy 不动**，就说明降的是 NLL 校准，不是融合。

**输出目录**：`/backup01/caiwang/DVM/runs/fug_signed_v1/diagnostics/val/oracle_beta/` → `oracle_beta_by_field.csv`、`oracle_beta.md`、`oracle_beta.json`

判读方式：

| oracle 结果 | 诊断 | 后续 |
|---|---|---|
| `beta_oracle ≈ 0` 且 `relative_change ≈ 0` | 无互补信息，或偏差主导（看 `bias_b/σb` 与理论降幅的差距） | 方法设定问题，封印融合路线 |
| `relative_change` 明显为负而学到 beta ≈ 0 | 有空间，门控没学到 | 优化/容量/选模问题，可修 |
| 类别 `temperature_explains_ratio` ≈ 100% | NLL 收益来自 logit 尺度而非信息 | 该字段不能作为融合有效的证据 |

注意一个容易搞反的量：**低相关不等于高收益**。若 σa ≫ σb，即使 ρ→0，可提取的相对降幅也只有 σb²/σa² 量级。判收益一律看 `relative_change` 与 `theory_relative_change`，不要只看 `error_corr`。

这项比继续调训练超参可靠得多：它给出**理想门控下的性能上界**，先确定上界值不值得追。

## 6. 三种结果分别意味着什么

| 观测 | 含义 | 下一步 |
|---|---|---|
| 数值字段仍全面变差，程度与旧版相近 | 失效与参数化无关，出在"用可见输入预测不可见最优系数"这一层 | 想法 A 整族封印，全力转想法 B（[idea-evaluation.md](idea-evaluation.md)） |
| 不再变差，但增益在噪声内（单 seed 无法区分） | 方向对、信号弱 | 加 3 seed 看是否稳定；A 只能作为 B 的消融，不能单独成文 |
| 显著优于两个专家 | 旧版退化确由凸组合与软标签造成 | A 复活为 Novel Method，但必须先排除外围归因：表格头复制初始化、更长训练、beta 上界放宽各自贡献多少 |

**第三种结果必须做归因消融**，否则按归属纪律（见 [idea-evaluation.md](idea-evaluation.md) 的五维评分一节）不能把增益记给融合公式。

## 7. 已知会卡住的两处代码

跑之前先知道，省一次调试：

1. **"去掉图像"消融跑不起来**：`TabularOnly`（[models/tip.py](../../models/tip.py#L154-L159)）与 `freeze_backbone` 分支（[models/tip.py](../../models/tip.py#L44-L58)）是死代码，`common.read_config` 恒把 `freeze_backbone` 设为 `False`（[common.py](../../common.py#L16)），且没有任何入口能选中 `TabularOnly`。若需要该消融，必须先接一条 `method` 通路。
2. **自然缺失实际为空**：预处理保留 17 字段全非缺失的行（[prepare.py](../../prepare.py#L144-L145)），所以 `observed` 恒真、`missing == mask`（[data/dvm.py](../../data/dvm.py#L152)）。这次观测可以照用，但结论只能表述为"完整数据上人工挖洞"，不能表述为"不完整数据填补"。

## 8. 记录格式

跑完把下面这张表填好贴回仓库，后续所有讨论都以它为准，避免再出现"拿旧版数字讨论新版"的情况：

| 项 | mean | tip_direct | tabular | multimodal | mixture |
|---|---|---|---|---|---|
| Accuracy | | | | | |
| Macro-F1 | | | | | |
| 标准化 MAE | | | | | |
| 标准化 RMSE | | | | | |
| 相对 multimodal 的 MAE 变化 | — | — | | — | |
| 变差的数值字段数 / 13 | — | — | | — | |

外加三行元信息：`beta` 均值与 p10/p90、`changed_tip_tensors` 数量、训练实际轮数（`profile.json`）。
