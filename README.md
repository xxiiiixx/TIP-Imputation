# TIP-Imputation

基于 TIP 的 DVM 图像—表格联合预训练与缺失值重建基线。使用 ResNet50、PyTorch Lightning 和单份 YAML 配置，保留两个评测参照：

| 实验名 | 行为 | 需要训练 |
|---|---|---|
| `mean` | 数值用训练集均值，类别用训练集众数 | 否 |
| `tip_direct` | 预训练 TIP 直接重建被遮盖字段 | 否 |

TIP 预训练入口保留，用于产出一份可复用的 checkpoint；两个评测实验共用这份权重与同一批评测 Mask。

## 阅读顺序

1. **本文件**：安装、数据和最短运行路径。
2. **[docs/CODE_GUIDE.md](docs/CODE_GUIDE.md)**：主要代码、Tensor shape、信息流、损失与训练入口。
3. **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**：两个实验的执行顺序、路径设置、输出与分析方法。
4. **[docs/TIP_differences.md](docs/TIP_differences.md)**：官方 TIP 来源、保留的算法行为及数据协议差异。
5. 需要准备数据时，从头执行 **[preprocess_dvm.ipynb](preprocess_dvm.ipynb)**。

## 安装

Python 3.12，依赖版本集中在 `requirements.txt`：

```bash
pip install -r requirements.txt
```

PyTorch 2.5.1、torchvision 0.20.1、Lightning 2.5.0.post0。GPU 环境使用与设备匹配的 PyTorch wheel。默认单设备、128×128 图像、batch 256；显存不足时在 YAML 调整 batch size。

## 数据与路径

所有路径都在 `configs/dvm.yaml` 中设置。当前路径沿用已有服务器目录；换机器时修改 YAML 即可。

| 配置项 | 用途 |
|---|---|
| `prepare.raw_root` | 原始 DVM，包含 `tables_V2.0/` |
| `data.root` | 处理后的表格、观测 Mask、manifest 和 metadata |
| `data.image_root` | 按 DVM 原目录保存的逐图像素 `.npy` |
| `output` | TIP 预训练输出 |
| `experiments.pretrained_checkpoint` | 两个评测实验共用的 TIP 权重 |
| `experiments.*.evaluation_output` | 各实验评测目录 |

`data.root` 包含 `metadata.json`，以及 train/val/test 各自的 `*_values.npy`、`*_observed.npy`、`*_manifest.csv`。values 为 float32 `[样本数,17]`，observed 为 bool；manifest 的每一行与表格数组一一对应。

图像 `.npy` 是 uint8 `[H,W,3]` RGB 像素，ResNet50 在前向中提取空间特征。Notebook 复用现有 `.npy`，缺少时从同名 JPG 转换。

完整样本协议 `raw_complete_case_train_only_v3`：关联四个尺寸后，删除任一输入字段缺失的广告，再筛选车型；按车型分层划分 40/10/50。词表和标准化统计只在训练集拟合。验证/测试出现词表外类别时，编码位置标为不可观测，不纳入评分。

## 运行

已有预处理数据与 TIP checkpoint 时，直接运行两个参照：

```bash
python evaluate.py --config configs/dvm.yaml --experiment mean
python evaluate.py --config configs/dvm.yaml --experiment tip_direct
```

重新准备共同 TIP checkpoint 时：

```bash
python prepare.py --config configs/dvm.yaml
python train.py --config configs/dvm.yaml
```

图像转换及完整数据检查在 Notebook 中执行。训练和评测目录已有内容时直接报错；重跑只需在 YAML 改为新的输出目录。

## 输出

训练输出 `config.yaml`、`metadata.json`、`metrics/version_0/metrics.csv`、`checkpoints/best.ckpt`、`last.ckpt` 和 `profile.json`。早停与最佳权重均监控 `val/mtr`；预训练最多 500 轮。

评测输出 `metrics.json` 与 `predictions.npz`：数值报告原单位 MAE/RMSE 及标准化宏平均，类别单独报告 Accuracy/Macro-F1，两者不合成单一跨量纲指标。

## 历史

本仓库曾包含一个固定 TIP、另训表格专家与字段门控的融合实验。两轮测量（单阶段与两阶段训练）显示该融合的 oracle 增益为 0.1% 量级，逐字段满足 `ρ·k ≈ 1`，源于两个专家共享嵌套输入：多模态专家的输入完整包含表格专家的输入，弱专家无法携带强专家缺少的信息。相应代码与结果已移除，可在 Git 历史中查阅：`b57140e` 及之前。
