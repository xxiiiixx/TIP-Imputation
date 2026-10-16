# TIP 预训练后的实验手册

适用于已经完成本仓库 TIP 预训练、准备评估填补能力并尝试既有 FUG 候选模型的阶段。本轮仅补充文档和路径配置，不修改 Python 实现、模型结构或默认训练超参。命令按当前 `train.py`、`evaluate.py` 和 `common.py` 接口编写。

先直接评测已有 TIP checkpoint，再从同一 checkpoint 分别训练 TIP-MTR 和 FUG。无需先重跑 500 轮预训练。FUG 是待验证候选方法，当前没有足够实验证据证明其有效性或新颖性。

## 1. 实验要回答什么

| 顺序 | 实验 | 目的 | 是否重新训练 |
|---|---|---|---|
| 1 | 均值/众数与 TIP-direct | 预训练得到的重建头能否直接填补，是否超过简单统计量 | 否 |
| 2 | TIP-direct 正常图像与打乱图像 | 正确图像配对是否帮助恢复字段 | 否 |
| 3 | TIP-MTR 与 FUG | 相同预训练起点和适配预算下，新模型是否有收益 | 两次填补适配 |
| 4 | 表格单模态、去效用监督、固定门控 | 收益来自图像、双专家还是效用门控 | 按诊断结果选择 |
| 5 | 缺失率、尺寸字段、模态扰动 | 收益在哪些条件下存在或失效 | 先评测已有模型 |
| 6 | 冻结方案后的 test、多种子 | 检查泛化与结果稳定性 | 必要的重复训练 |

前五步在 **val** 上开发；不要根据 test 结果反复选择模型或超参。最终比较时所有模型使用同一数据版本、split、评测 Mask 和类别解码方式。

## 2. 路径只在 YAML 中维护

修改 `configs/dvm.yaml`，不要在下面命令中填写服务器绝对路径：

| 配置键 | 含义 |
|---|---|
| `data.root` | 与预训练一致的表格 NPY、manifest 和 metadata 目录 |
| `data.image_root` | manifest 中图像相对路径的根目录 |
| `prepare.raw_root` | 原始数据目录；已有预处理结果时本实验不使用它 |
| `experiments.pretrained_checkpoint` | 已完成预训练、实际选定的 checkpoint |
| `experiments.results_root` | 本轮评测 JSON/NPZ 的总目录 |
| `experiments.runs.*` | 各次适配训练独立的输出目录 |

`output`、`init_checkpoint`、`resume` 和 `evaluation.output` 是现有程序原生读取的配置。新增 `experiments` 是本手册的路径清单：**程序不会自动展开它**；下面准备段读取清单，再把路径传给已有入口。这样无需修改 Python，也无需复制多份模型配置。YAML 不支持 `${...}` 插值。

已有 checkpoint 的文件名不一定是 `best.ckpt`，请以真实文件和训练记录为准。后续新训练按照当前实现保存 `checkpoints/best.ckpt` 和 `checkpoints/last.ckpt`。新实验使用空的输出目录，避免覆盖已有 best 或混淆 CSV 版本。

在项目根目录、已安装依赖的环境中使用 **Bash**。以下准备段每个新终端执行一次，后续代码块在同一终端依次执行：

```bash
CFG=configs/dvm.yaml
cfg_path() {
  python - "$CFG" "$1" <<'PY'
import sys
import yaml
with open(sys.argv[1], encoding="utf-8") as f:
    value = yaml.safe_load(f)
for part in sys.argv[2].split("."):
    value = value[part]
if not isinstance(value, str) or not value:
    raise ValueError("配置路径必须为非空字符串")
print(value)
PY
}
PRETRAINED="$(cfg_path experiments.pretrained_checkpoint)"
RESULTS="$(cfg_path experiments.results_root)"
TIP_RUN="$(cfg_path experiments.runs.tip_mtr)"
FUG_RUN="$(cfg_path experiments.runs.fug)"
test -f "$PRETRAINED" || { echo "请修正 experiments.pretrained_checkpoint"; return 1 2>/dev/null || exit 1; }

# 主比较统一协议；所有路径均从 YAML 获取。
EVAL=(evaluation.split=val evaluation.mechanism=mcar
      evaluation.mask_rate=0.5 evaluation.seed=2024
      evaluation.categorical_decoding=global evaluation.image=normal)
ADAPT=(stage=impute seed=2022 trainer.max_epochs=100
       resume=null "init_checkpoint=$PRETRAINED"
       early_stopping.enabled=true early_stopping.monitor=val/mtr
       early_stopping.patience=50 early_stopping.min_delta=0.0001)
```

这里的 100 轮是**首次适配的最大预算**，不是声称已确定的最佳超参；不同于预训练默认 500 轮。TIP-MTR 和 FUG 使用同一预算、学习率、warmup、训练 Mask、数据和选模规则。若要调整，依据 val 结果统一调整两者，换输出目录重新开始。所有覆盖值由训练入口写入该次运行的 `config.yaml`。

## 3. 先固定已有训练结果

确认预训练输出目录中的 `config.yaml`、`metadata.json`、`profile.json`（若该次版本有生成）和 `metrics/version_*/metrics.csv`，记录实际训练轮数、选模指标和 checkpoint。保留预训练输出，不把适配训练写回该目录。

当前代码默认以 `val/mtr` 最小保存 best，开启早停，`patience=50`、`min_delta=0.0001`。500 是最大轮数，不要求一定跑满；patience 按验证检查计数，默认每轮验证一次。best checkpoint 记录最小监控值，早停的“有效改善”另受 min_delta 约束。旧训练是否用了这些规则，应查当时配置，不能由现在的 YAML 推断。

不要重新拟合编码词典或标准化统计，不要混用删除缺失行之前的旧数据。当前完整样本筛选协议只支持“完整样本上的人工缺失”结论；它存在完整样本选择偏差，不能直接证明对真实自然缺失同样有效。`load_model` 会核对 metadata，但这不等于验证了所有数据文件内容；实验期间需固定 manifest 和数组内容。

## 4. 不训练，直接测预训练 TIP 的填补能力

```bash
python evaluate.py --config "$CFG" --baseline mean_mode --set \
  "${EVAL[@]}" "evaluation.output=$RESULTS/val/mean_mode.json"

python evaluate.py --config "$CFG" --checkpoint "$PRETRAINED" --set \
  "${EVAL[@]}" "evaluation.output=$RESULTS/val/tip_direct.json"

python evaluate.py --config "$CFG" --checkpoint "$PRETRAINED" --set \
  "${EVAL[@]}" evaluation.image=shuffle \
  "evaluation.output=$RESULTS/val/tip_direct_shuffle.json"
```

TIP-direct 不训练新预测头，直接使用预训练模型已有的重建输出。均值/众数只由 train 的已观测值计算。评测的人工缺失位置从输入清除，真值仅用于评分；只对有真值且被评测 Mask 遮盖的单元统计指标。

先逐字段看 TIP 是否超过均值/众数。打乱图像后性能下降，说明模型依赖正确配对信息；没有下降可能是图像帮助有限、模型未利用图像或评测不敏感，应结合字段检查。打乱图像是一种分布扰动，单独这一项不能证明因果效用，也不替代训练后的单模态基线。

每次生成同名 `.json` 和 `.npz`。NPZ 包含 `predictions`、`targets`、`mask`、`sample_ids`；同协议比较前可核对 mask 和 sample_ids 完全一致。重复相同输出路径会覆盖结果。

## 5. 同起点训练 TIP-MTR 和新模型 FUG

```bash
# TIP-MTR：保留 TIP 结构，适配阶段只优化重建目标。
python train.py --config "$CFG" --set "${ADAPT[@]}" \
  method=tip "output=$TIP_RUN"

# FUG：首次比较关闭图像错配增强，先检验既有双专家/效用门控机制。
python train.py --config "$CFG" --set "${ADAPT[@]}" \
  method=gated gate.shuffle_probability=0.0 "output=$FUG_RUN"
```

两者都从 `PRETRAINED` 加载，不把 TIP-MTR 适配后的 checkpoint 再交给 FUG。`init_checkpoint` 只加载权重；`resume=null` 表示开始新的适配训练。FUG 新表格专家头由已有预测头初始化，门控新初始化；它增加参数量和训练目标，不应称为与 TIP 等参数量。此比较使用相同最大 epoch，仍需记录实际耗时和早停轮数。

`stage=impute` 中 TIP-MTR 只优化 MTR；FUG 优化混合重建、专家辅助项和效用监督项。图像处理采用适配阶段已有的 resize 路径，不使用预训练强增强。没有显式冻结编码器，参与损失的主干参数可更新。共同监控 `val/mtr`，避免把 FUG 多出来的辅助损失总和与 TIP 的总损失直接比较。

本轮首次 FUG 实验将 `gate.shuffle_probability` 从默认 0.25 覆盖为 0；这是为了将门控机制和图像错配增强的作用分开验证，并未修改 YAML 的方法默认值。其余门控参数沿用 YAML。

训练完成后：

```bash
python evaluate.py --config "$CFG" --checkpoint "$TIP_RUN/checkpoints/best.ckpt" --set \
  "${EVAL[@]}" "evaluation.output=$RESULTS/val/tip_mtr.json"

python evaluate.py --config "$CFG" --checkpoint "$FUG_RUN/checkpoints/best.ckpt" --set \
  "${EVAL[@]}" "evaluation.output=$RESULTS/val/fug.json"
```

评测从 checkpoint 恢复对应模型类型，不需要在评测命令中加 `method=gated`。仅修改评测配置的 method 不会把 TIP 变成已训练的新模型。

先填写下面四行，全部使用实际 JSON，不预填结果：

| 模型 | 类别 Accuracy ↑ | 类别 Macro-F1 ↑ | 标准化 MAE ↓ | 标准化 RMSE ↓ |
|---|---|---|---|---|
| 均值/众数 | 待运行 | 待运行 | 待运行 | 待运行 |
| TIP-direct | 待运行 | 待运行 | 待运行 | 待运行 |
| TIP-MTR | 待运行 | 待运行 | 待运行 | 待运行 |
| FUG（无错配增强） | 待运行 | 待运行 | 待运行 | 待运行 |

对应 JSON 的 `categorical_macro_over_fields` 和 `numerical_macro_standardized`。同时报告每字段类别指标及数值原单位 MAE/RMSE，尤其检查 Wheelbase/Height/Width/Length。不能把价格、长度等不同量纲的原始误差直接平均，也不能把类别和数值指标加成一个未经定义的总分。

若 TIP-MTR 比 TIP-direct 好，只能说明适配有用；若 FUG 比 TIP-MTR 好，才支持进一步研究候选机制。单个种子的小差异仍不足以宣称改进成立。

## 6. 有针对性地追加训练对照

无需一开始运行所有消融。FUG 有收益时优先定位收益来源；没有收益时先检查逐字段结果、训练曲线与图像敏感性。

```bash
# A. 无本项目 TIP 预训练：同预算重建训练，衡量初始化的作用。
python train.py --config "$CFG" --set "${ADAPT[@]}" method=tip \
  init_checkpoint=null "output=$(cfg_path experiments.runs.tip_mtr_scratch)"

# B. 去图像适配：仍从同一多模态预训练 checkpoint 初始化。
python train.py --config "$CFG" --set "${ADAPT[@]}" method=tabular \
  "output=$(cfg_path experiments.runs.tabular)"

# C. 保留可学习门控与专家辅助损失，去掉效用监督。
python train.py --config "$CFG" --set "${ADAPT[@]}" method=gated \
  gate.shuffle_probability=0.0 gate.utility_weight=0.0 \
  "output=$(cfg_path experiments.runs.fug_no_utility)"

# D. 固定等权双专家：与 C 比较可学习门控的作用。
python train.py --config "$CFG" --set "${ADAPT[@]}" method=gated \
  gate.shuffle_probability=0.0 gate.utility_weight=0.0 gate.fixed_weight=0.5 \
  "output=$(cfg_path experiments.runs.fug_fixed)"

# E. 在主 FUG 基础上增加既有错配增强。
python train.py --config "$CFG" --set "${ADAPT[@]}" method=gated \
  gate.shuffle_probability=0.25 "output=$(cfg_path experiments.runs.fug_shuffle)"
```

A 在当前 `model.resnet_weights=none` 下是随机初始化；若改为预训练视觉权重，应准确改名。A 与 TIP-MTR 比较的是固定适配预算下 TIP 初始化的收益，并非总训练计算量匹配。B 仍继承多模态预训练的表格表示，不是从头预训练的纯表格基线；当前对象还保留未使用的视觉参数，不能据总参数数目判断单模态效率。

仅对已完成训练的消融执行下面循环；列表中删除尚未训练的名字：

```bash
for name in tip_mtr_scratch tabular fug_no_utility fug_fixed fug_shuffle; do
  RUN="$(cfg_path "experiments.runs.$name")"
  python evaluate.py --config "$CFG" --checkpoint "$RUN/checkpoints/best.ckpt" --set \
    "${EVAL[@]}" "evaluation.output=$RESULTS/val/$name.json"
done
```

## 7. 缺失率、字段和图像诊断

下面只改变评测缺失率，不重新训练，回答训练 Mask 比率固定为 0.5 时的缺失率迁移能力。若分别按不同 Mask 比率重训，属于另一组实验，应单独记录。

```bash
for rate in 0.1 0.3 0.5 0.7; do
  python evaluate.py --config "$CFG" --baseline mean_mode --set "${EVAL[@]}" \
    "evaluation.mask_rate=$rate" "evaluation.output=$RESULTS/val/rate_$rate/mean_mode.json"
  for name in tip_direct tip_mtr fug; do
    case "$name" in
      tip_direct) CHECKPOINT="$PRETRAINED" ;;
      *) RUN="$(cfg_path "experiments.runs.$name")"; CHECKPOINT="$RUN/checkpoints/best.ckpt" ;;
    esac
    python evaluate.py --config "$CFG" --checkpoint "$CHECKPOINT" --set "${EVAL[@]}" \
      "evaluation.mask_rate=$rate" "evaluation.output=$RESULTS/val/rate_$rate/$name.json"
  done
done

# 同时遮住四个尺寸；fields 使用 [四个类别字段, 十三个数值字段] 的零基索引。
for name in tip_mtr fug; do
  RUN="$(cfg_path "experiments.runs.$name")"
  python evaluate.py --config "$CFG" --checkpoint "$RUN/checkpoints/best.ckpt" --set \
    "${EVAL[@]}" evaluation.mechanism=column 'evaluation.fields=[4,5,6,7]' \
    "evaluation.output=$RESULTS/val/four_dimensions/$name.json"
  python evaluate.py --config "$CFG" --checkpoint "$RUN/checkpoints/best.ckpt" --set \
    "${EVAL[@]}" evaluation.image=shuffle \
    "evaluation.output=$RESULTS/val/shuffle/$name.json"
done
```

指定 `column` 且 fields 非空时按这些字段整列遮盖，mask_rate 不决定遮盖数量。四个尺寸对应 Wheelbase、Height、Width、Length；它与“删除尺寸缺失的广告”不同，是在完整样本上人为隐藏尺寸后验证预测。

主表固定 `global` 类别解码，与当前官方兼容逻辑对齐；它允许预测落到其他字段的类别区间。可另做 `evaluation.categorical_decoding=legal` 的统一后处理对照，但所有模型必须一起换，单独标记结果。legal 是限制同一个共享分类输出的合法区间，不是训练了新的独立分类头。

MAR/MNAR 放在 MCAR 之后。现有 MAR 生成器可以用始终可见的数值 anchor=4（Wheelbase）控制缺失概率，但实际比例需看 `achieved_mask_rate`，不能只看配置值。现有 MNAR 对编码后的类别 ID 也施加数值函数，对无序类别缺乏可靠语义，因此不应直接作为严肃的混合类型 MNAR 结论；需要后续单独制定机制，本轮不改代码。

## 8. 冻结方案后再运行 test

确认主比较及所需消融完成、选模规则固定后执行。以下显式覆盖 split，不修改前面 val 协议数组：

```bash
python evaluate.py --config "$CFG" --baseline mean_mode --set "${EVAL[@]}" \
  evaluation.split=test "evaluation.output=$RESULTS/test/mean_mode.json"

python evaluate.py --config "$CFG" --checkpoint "$PRETRAINED" --set "${EVAL[@]}" \
  evaluation.split=test "evaluation.output=$RESULTS/test/tip_direct.json"

for name in tip_mtr fug; do
  RUN="$(cfg_path "experiments.runs.$name")"
  python evaluate.py --config "$CFG" --checkpoint "$RUN/checkpoints/best.ckpt" --set \
    "${EVAL[@]}" evaluation.split=test "evaluation.output=$RESULTS/test/$name.json"
done
```

最后对固定方案做至少三个训练种子（例如 2022、2023、2024）。每个种子使用独立 YAML 副本，将所有 experiments 输出目录改成该种子的目录；保持 pretrained_checkpoint 相同，在训练命令末尾覆盖 `seed`。保留 `data.val_seed` 和 `evaluation.seed`，使比较的验证/评测 Mask 不变。不要复用已有目录覆盖结果。

这测量的是**固定预训练权重后的适配波动**。只换 evaluation.seed 测到的是 Mask 波动；完整预训练稳定性需要多次预训练，两者不能混称。报告每字段及类型宏平均的多种子均值/标准差。若要检验统计不确定性，可后续按广告样本对 NPZ 做配对重采样，避免把同一广告的字段当成独立样本。

## 9. 如何理解损失、输出和证据边界

- `val/mtr` 用于训练期间选模和早停，不能替代填补指标。训练验证按行固定遮盖数量；evaluate 的 MCAR 从全部已观测单元抽样。两者 Mask 协议和损失汇总不同，数值不能直接对等比较。
- 训练输出：`config.yaml`、`metadata.json`、`checkpoints/best.ckpt`、`checkpoints/last.ckpt`、`metrics/version_*/metrics.csv`、`profile.json`。正常 fit 结束后才写 profile；中断恢复使用原运行配置和 `resume`，不要同时设 init_checkpoint，也不要改变 scheduler 总轮数。
- 评测输出：JSON 指标/协议和 NPZ 预测/真值/Mask/样本 ID。`seconds` 是当前脚本测得的整段评测耗时，包含模型加载或统计基线准备，并非严格的 GPU 内核延迟基准。训练 profile 记录耗时、参数和可用的峰值显存；比较时注明硬件与批量。
- 成果表保留训练配置、checkpoint、数据版本和代码 commit。metadata 校验通过、能够运行、指标提升、论文创新成立，是不同层级的证据。
- DVM 单数据集上的收益不足以支持广泛泛化或 CCF-A 投稿结论；进一步需要跨数据集验证、可靠缺失机制、近期相关工作比较和稳定消融。本轮先完成可归因的 DVM 实验，不增加多数据集工程。

## 10. 本轮执行状态

本轮交付是可执行接口对应的实验文档与路径配置。已核对现有 CLI、配置键、checkpoint 加载和输出文件逻辑，并检查 YAML、命令语法及配置覆盖。没有在本文编写环境中读取你的训练 checkpoint、执行 DVM 训练或获得填补分数。文中所有结果均标记待运行；预训练完成情况来自你的说明，收敛情况应由你的运行日志确认。
