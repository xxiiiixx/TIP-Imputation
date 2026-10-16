# TIP-Imputation

基于官方 TIP 的 DVM 图像辅助表格填补项目。沿用上一轮技术路线：**ResNet50 + 表格 Transformer + 跨模态融合 + ITC/ITM/MTR 预训练**，随后独立执行数值/类别填补适配。模型与优化超参不变，不含 Hydra、WandB、其他数据集或下游分类任务。

官方来源：[siyi-wind/TIP](https://github.com/siyi-wind/TIP/tree/87c19085843314262ccc077a86ebb3368d903727)。逐项差异、原因和优缺点见 [TIP_differences.md](TIP_differences.md)；保留的候选方法见 [METHOD.md](METHOD.md)。

预训练已完成时，请直接阅读 [预训练后实验手册（EXPERIMENTS.md）](EXPERIMENTS.md)：先测预训练 TIP 的填补能力，再公平比较 TIP-MTR 与 FUG。实验路径集中在 `configs/dvm.yaml` 的 `experiments` 区块；本文下方保留通用接口示例。

## 文件与阅读顺序

| 文件 | 内容 |
|---|---|
| `preprocess_dvm.ipynb` | 从原始 CSV/JPG/NPY 到训练输入的分步预处理，建议首先阅读 |
| `prepare.py` | Notebook 与命令行共用的数据清洗、划分、编码、保存函数 |
| `data/dvm.py` | 逐图 NPY 加载、Mask、增强与 LightningDataModule |
| `models/blocks.py` | 字段编码、自注意力、跨模态融合、重建头 |
| `models/losses.py`、`models/tip.py` | 官方核心 Loss、Lightning 预训练/适配 |
| `models/imputer.py` | 上一轮 FUG 候选原型，与 TIP 主体隔离 |
| `train.py`、`evaluate.py`、`impute.py` | 训练、人工缺失评测、自然缺失导出 |
| `common.py`、`configs/dvm.yaml` | 配置读取、checkpoint 加载及集中参数 |
| `tools/` | 必要的图像转换、全量数据检查和官方权重导入 |

本轮交付已移除临时测试、合成数据生成器、调试/诊断脚本、运行日志和大篇幅研究材料；不包含数据、权重或缓存。代码说明保留输入输出、Tensor Shape 和关键逻辑，不逐行解释基础语法。

## 环境

使用 Python 3.12，核心依赖已固定。实际验证使用 PyTorch 2.5.1 CPU、torchvision 0.20.1、Lightning 2.5.0.post0。

```bash
python -m venv .venv
# Linux/macOS；Windows 使用 .venv\Scripts\activate
source .venv/bin/activate
python -m pip install -r requirements.txt
# Notebook 编辑/运行环境单独安装
python -m pip install jupyterlab
jupyter lab preprocess_dvm.ipynb
```

仅 CPU 时可先安装 CPU wheel，再安装其余依赖：

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

GPU 请使用与驱动匹配的 PyTorch wheel。未做 GPU 验证。无需安装 lightly/bolts，等价投影与调度逻辑已直接写在模型中。

## 数据准备

当前 raw 流程只保留 **17 个输入字段全部完整**的广告：保留官方前期两次 dropna（包括 viewpoint），关联四个物理尺寸后删除任一输入缺失的行，最后按剩余广告数筛选车型≥100。尺寸≤0、无法解析或非有限数值，以及空白类别，均按缺失处理。Notebook/CLI 输出每阶段广告数、车型数和减少数量，metadata 同时记录。

数据协议为 `raw_complete_case_train_only_v3`。默认数据目录改为 `datasets/dvm_complete_v3`，预训练输出改为 `runs/tip_complete_v3`，避免覆盖上一版；模型、Loss、Mask 和优化参数不变。这是完整样本上的人工缺失实验，**不同于官方的数据处理，也不同于保留自然缺失的 v2**；删除可能改变车型分布，分数不能直接作为相对 v2 的性能提升。

**更新后请重启 Notebook 内核，从第一个单元格重跑，并重新预训练。** 不要混用旧 metadata、索引或 checkpoint。本次没有实际 DVM 表，删除后的广告数/车型数及性能必须由真实运行确认，不能承诺等于官方。

在 `configs/dvm.yaml` 修改三个路径：`prepare.raw_root`、`data.image_root`、`data.root`。默认结构：

```text
datasets/DVM/
├── tables_V2.0/
│   ├── Ad_table.csv
│   ├── Price_table.csv
│   ├── Image_table.csv
│   └── Ad_table (extra).csv
└── resized_DVM/<文件名前四段>/<Image_name>.jpg 或 .npy
```

从项目根目录打开 **`preprocess_dvm.ipynb`，按顺序执行全部单元格**。它展示输入表、缺失情况、划分比例、词典/标准化统计、样本索引、图像 shape/dtype，以及 Dataset 最终接收的输入。先执行前期两次 dropna，再关联尺寸并删除不完整输入，最后筛选车型；只在 train 拟合统计量，不按车型补目标、不加尺寸 jitter。

不使用 Notebook 时，同一流程的命令为：

```bash
python prepare.py --config configs/dvm.yaml --source raw
python tools/convert_images.py --prepared datasets/dvm_complete_v3 --image-root datasets/DVM/resized_DVM
python tools/inspect_data.py --config configs/dvm.yaml
```

图像转换只补齐缺少的 NPY，并检查已有 NPY。它是 **uint8 `[H,W,3]` RGB 像素**，不是预计算 ResNet 特征；训练中仍用可训练 ResNet50 获取空间网格。默认输入 128×128，视觉特征 `[B,2048,4,4]`。已有 CHW、浮点或特征数组不会被猜测性转换。

准备目录保存：`metadata.json`，以及 train/val/test 各自的 `*_values.npy`（float32 `[N,17]`）、`*_observed.npy`（bool 同形状）、`*_manifest.csv`（sample_id,image_npy）。类别在前 4 列，数值在后 13 列；类别 ID 为每列局部编码，模型内部再加 offset。

原始字段完整不等于编码后所有单元都可监督：验证/测试仍可能出现训练词表外类别（OOV），这些位置设置 `observed=False`，数量写入 metadata。不会利用验证/测试词表，也不会静默删除 OOV 行。这些单元没有可用监督答案，不能算作评测成功；填补导出也只能输出训练词表中的类别。数值逆变换恢复原单位，但存在 float32 舍入。

若已有官方导出，可使用原有导入功能，保持其数值不变：

```bash
python prepare.py --config configs/dvm.yaml --source official --official-dir datasets/DVM/features --set data.root=datasets/dvm_official
python tools/inspect_data.py --config configs/dvm.yaml --set data.root=datasets/dvm_official
```

所需文件：每个 split 的 `*_ids_all_views.pt`、`*_paths_all_views.pt`、`dvm_full_features_*_noOH_all_views.csv`、`dvm_features_*_noOH_all_views_physical_jittered_50_reordered.csv`，以及 `tabular_lengths_all_views_physical_reordered.pt`。仅加载可信 PT/checkpoint。之后训练/评测也必须指定相同 `data.root`。

官方导入不能撤销原来的预填补/统计处理，不能恢复原物理单位；它与 raw 协议不是同一数据基准，不应混表比较。

## Notebook 完整性断言失败

若 `frame[fields].notna().all().all()` 失败，说明清洗返回表仍有缺失。v3 的 `merge_tables` 已在返回前对这 17 列执行 `dropna`；优先检查旧内核缓存和脚本/Notebook 混用，不能仅凭异常确定原因，也不要删除断言或在 Notebook 末尾重复清洗绕过它。

先同步整个项目，再重启内核并从第一个代码单元执行。Notebook 会重新加载 `prepare.py`，显示实际源码路径和 `raw_complete_case_train_only_v3` 协议；请检查路径确实属于当前项目。清洗计数最后应有“完整样本清洗”和“完整样本筛选车型”两行。

若仍失败，请保留报错中各字段缺失数，以及源码路径、协议和完整阶段计数。后续划分/编码/保存暂不执行，避免使用旧 frame。

## 训练与评测

所有超参仍集中在一个 YAML，`--set` 只覆盖已有键。默认 batch=256、最多 500 epoch、dim=512、表格/融合各 4 层；ResNet50 **随机初始化、全部可训练**。

```bash
# TIP 三损失预训练；当前默认按 val/mtr 选模并早停
python train.py --config configs/dvm.yaml
# 填补研究使用验证重建损失最低的 best.ckpt
python evaluate.py --config configs/dvm.yaml --checkpoint runs/tip_complete_v3/checkpoints/best.ckpt --set evaluation.output=runs/tip_direct.json
# 相同预训练基础上的 MTR 填补适配
python train.py --config configs/dvm.yaml --set stage=impute output=runs/tip_mtr init_checkpoint=runs/tip_complete_v3/checkpoints/best.ckpt trainer.max_epochs=100
python evaluate.py --config configs/dvm.yaml --checkpoint runs/tip_mtr/checkpoints/best.ckpt --set evaluation.output=runs/tip_mtr.json
# 训练集均值/众数对照
python evaluate.py --config configs/dvm.yaml --baseline mean_mode --set evaluation.output=runs/mean_mode.json
```

训练保存 `last.ckpt` 以及验证指标最低的 `best.ckpt`。默认以 **`val/mtr`** 同时控制选模和早停，500 是训练上限，不要求一定跑满；关闭早停才执行固定轮数。

```yaml
early_stopping:
  enabled: true
  monitor: val/mtr
  patience: 50
  min_delta: 0.0001
```

- `val/mtr` 是已有的重建损失：人工遮盖位置上的类别负对数概率与标准化数值 MSE 分别平均，再取两者均值；沿用按 batch 大小加权的 epoch 日志。它不是原单位 RMSE，也不是全部验证单元的重新归约。
- `val/loss` 在预训练时是 `(ITC+ITM+MTR)/3`；门控适配时还含专家/门控辅助项。用 `val/mtr` 选模更直接对应填补，但训练仍保留原损失，ITC/ITM 继续记录。
- 验证按 `val_seed+行号` 固定 mask，图像只 resize。早停在完整验证结束后检查；默认每轮验证一次，连续 50 次没有超过 `1e-4` 的绝对下降才停止。patience 统计验证次数，不是梯度步；调整验证频率后不能再直接等同轮数。NaN/inf 会触发非有限值停止，需要排查数值问题。
- `patience=50`、`min_delta=1e-4` 是保守起点，未依据真实训练曲线调优。`best.ckpt` 按严格最低值保存，不要求超过 min_delta；因此微小改善可能更新 best，却不重置早停计数。
- 停止后不会自动把内存模型或 `last.ckpt` 回退到 best。评测和后续适配明确加载 `best.ckpt`；`last.ckpt` 用于恢复训练。关闭文件名自动加版本号，当前 run 的最佳模型始终写入 `best.ckpt`。**新实验使用新的 output，避免覆盖既有 run。**
- cosine 调度的终点仍为 500，不会因早停自动压缩。因此早停可能在后期较低学习率阶段之前结束；若曲线仅暂时平台，应延长耐心值或用关闭早停的对照检验。同一实验组统一 mask、选模和早停规则，测试集不参与选择。

```bash
# 已有训练目录时，为这次 val/mtr 早停实验新建输出目录
python train.py --config configs/dvm.yaml --set output=runs/tip_mtr_earlystop
python evaluate.py --config configs/dvm.yaml --checkpoint runs/tip_mtr_earlystop/checkpoints/best.ckpt --set evaluation.output=runs/tip_mtr_earlystop/test.json
# 固定 500 轮对照：最后一轮权重用于比较，不能称为早停结果
python train.py --config configs/dvm.yaml --set early_stopping.enabled=false early_stopping.monitor=val/loss output=runs/tip_fixed500
python evaluate.py --config configs/dvm.yaml --checkpoint runs/tip_fixed500/checkpoints/last.ckpt --set evaluation.output=runs/tip_fixed500/test.json
```

**早停 / best 选模偏离官方固定预算、最后 epoch 协议**。固定 500 轮也不撤销 raw v3 与官方数据预处理的差异。模型结构和三项预训练损失均不因早停改变。


```bash
# 从同一配置恢复完整训练状态；max_epochs 仍是原来的总 epoch 数
python train.py --config configs/dvm.yaml --set resume=runs/tip_complete_v3/checkpoints/last.ckpt
# 已有官方权重的严格参数名转换；仅用于推理或热启动，不用于 resume
python tools/import_checkpoint.py --config configs/dvm.yaml --input checkpoints/official_tip.ckpt --output checkpoints/converted_tip.ckpt --set data.root=datasets/dvm_official
```

`init_checkpoint` 只读参数并重新建立优化器；`resume` 恢复完整训练状态，二者不要同时配置。 新版 checkpoint 续训要求早停配置一致，并恢复其 best_score/wait_count；使用相同 output 可保留完整选模记录。旧版没有早停状态时，可以从 last 继续，计数从恢复后的验证开始；默认监控从 val/loss 改为 val/mtr 时，best 也只覆盖恢复后的验证，不能冒称整个历史最佳。为旧版迁移使用新 output 并单独标记该实验，不改变 max_epochs。官方 checkpoint 的真实文件尚未提供，映射仅通过合成验证。

## 保留的候选方法与消融

```bash
# FUG 候选原型，参数与上一轮一致
python train.py --config configs/dvm.yaml --set stage=impute method=gated output=runs/fug init_checkpoint=runs/tip_complete_v3/checkpoints/best.ckpt trainer.max_epochs=100
python evaluate.py --config configs/dvm.yaml --checkpoint runs/fug/checkpoints/best.ckpt --set evaluation.output=runs/fug.json
# 去图像适配：模型 forward 不读取图像
python train.py --config configs/dvm.yaml --set stage=impute method=tabular output=runs/tabular init_checkpoint=runs/tip_complete_v3/checkpoints/best.ckpt trainer.max_epochs=100
# 无效用监督；同时关闭错配，隔离门控监督的作用
python train.py --config configs/dvm.yaml --set stage=impute method=gated gate.utility_weight=0 gate.shuffle_probability=0 output=runs/no_utility init_checkpoint=runs/tip_complete_v3/checkpoints/best.ckpt trainer.max_epochs=100
```

其他既有消融键：`gate.expert_weight=0` 移除专家辅助监督；`gate.fixed_weight=0.5 gate.utility_weight=0` 固定等权；`gate.shuffle_probability=0` 关闭训练图像错配。改变训练参数需训练独立 run；evaluate 从 checkpoint 恢复模型配置，不能通过改 YAML 冒充重新训练。

## 评价指标与导出

```bash
python evaluate.py --config configs/dvm.yaml --checkpoint runs/fug/checkpoints/best.ckpt --set evaluation.mask_rate=0.3 evaluation.output=runs/mcar30.json
python evaluate.py --config configs/dvm.yaml --checkpoint runs/fug/checkpoints/best.ckpt --set evaluation.mechanism=mar evaluation.mask_rate=0.3 evaluation.output=runs/mar.json
python evaluate.py --config configs/dvm.yaml --checkpoint runs/fug/checkpoints/best.ckpt --set evaluation.mechanism=mnar evaluation.mask_rate=0.3 evaluation.output=runs/mnar.json
python evaluate.py --config configs/dvm.yaml --checkpoint runs/fug/checkpoints/best.ckpt --set evaluation.mechanism=column 'evaluation.fields=[0,1]' evaluation.output=runs/column.json
python evaluate.py --config configs/dvm.yaml --checkpoint runs/fug/checkpoints/best.ckpt --set evaluation.image=shuffle evaluation.output=runs/shuffle.json
python impute.py --config configs/dvm.yaml --checkpoint runs/fug/checkpoints/best.ckpt --output runs/filled.csv
```

指标仅在有真值且被人工遮盖的单元上计算。类别逐字段 Accuracy/Macro-F1；数值逐字段 MAE/RMSE，跨字段只平均标准化误差。默认类别 global 解码保留官方输出空间，`evaluation.categorical_decoding=legal` 限定字段类别；不能用不同策略比较方法。自然缺失 CSV 固定 legal 解码，不覆盖 prepared 数据中 observed=True 的单元。

MAR 要求 anchor 始终可见，默认字段 4=Wheelbase；真实数据不满足时需指定可用条件字段并报告。MNAR 只是模拟器按字段自身值生成 mask，模型不能读取隐藏真值；类别 ID 的顺序没有天然数值意义。缺失比例、种子与机制必须随结果报告，同一个评测 mask 用于所有方法。

运行输出：配置/metadata、CSV 指标、best/last checkpoint、耗时及参数量摘要；profile.json 另记录 monitor、best_score、epochs_completed 和 early_stopped；评测 JSON+NPZ（预测、真值、mask、ID）；填补 CSV+filled_mask.npy。NPZ 内真值只作离线评分，不得重新作为推理输入。

## 验证与限制

上一轮完成核心数值对照、前向/反向、数据处理检查、合成原始 CSV/JPG 的 Notebook 逐单元执行及与 CLI 输出一致性检查、Lightning 短训练、填补评测和导出。Notebook 代码在同一 IPython 会话依次执行；当前环境不允许启动 Jupyter TCP 内核，未验证浏览器交互界面。按要求不交付测试代码与详细报告。

实际 DVM/用户 NPY、真实官方 checkpoint 和 GPU 未提供，尚未验证真实数据上的训练结果或方法收益。FUG 仍有新颖性重合风险，本轮不作提升声明。

仅支持单设备；ITM 每批至少两条样本，保留官方末尾小批次，末批恰好 1 条时请调整 batch_size。小规模短跑须满足 `trainer.max_epochs > optim.warmup_epochs`。完整多 worker 随机数消费不保证逐 bit 重放。正式训练前先短跑测量资源，不从合成 CPU 时间估算 500 epoch 成本。

本次完整样本修改通过合成表验证：部分/全部尺寸缺失、非法尺寸、基础字段缺失、空白类别、删行后车型阈值、阶段计数、固定种子划分、训练集统计、OOV 和保存后的图像索引对齐。全部 Python 与 Notebook 代码单元通过语法检查。本轮环境缺少 PyTorch，验证直接执行实际源码中的预处理函数，未重跑完整 Notebook、模型训练或真实 DVM；不能据此声称性能提升。

## 仓库协作

本项目位于独立仓库 `xxiiiixx/TIP-Imputation`；安装、Notebook 与训练命令均从仓库根目录执行。

每项修改使用独立分支和 PR，记录修改动机、实际验证及未运行项。真实 DVM 的阶段计数和指标需实际运行后记录；数据、权重、环境与运行产物留在本地，已由本目录 `.gitignore` 排除。

