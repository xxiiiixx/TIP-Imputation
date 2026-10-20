# TIP-Imputation

基于 TIP 的 DVM 图像—表格联合预训练与混合类型缺失值填补。使用 ResNet50、PyTorch Lightning 和单份 YAML 配置，保留三个填补实验：

| 实验名 | 行为 | 需要训练 |
|---|---|---|
| `mean` | 数值用训练集均值，类别用训练集众数 | 否 |
| `tip_direct` | 预训练 TIP 直接重建被遮盖字段 | 否 |
| `fug_frozen` | 固定整个 TIP，联合训练表格专家头和字段融合门控 | 是 |

TIP 预训练入口仍保留，供准备共同的初始化 checkpoint。FUG 使用数值/类别独立门控，隐藏层为 `256→64`，输出 `beta=2*tanh(z)`；数值预测与类别 logits 按 `TIP + beta*(表格−TIP)` 融合。

## 阅读顺序

1. **本文件**：安装、数据和最短运行路径。
2. **[docs/RESULTS.md](docs/RESULTS.md)**：现有 DVM 结果、可直接得到的结论及对应原始文件。
3. **[docs/CODE_GUIDE.md](docs/CODE_GUIDE.md)**：主要代码、Tensor shape、门控公式、损失和梯度路径。
4. **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**：三个实验的执行顺序、路径设置、输出与分析方法。
5. **[docs/TIP_differences.md](docs/TIP_differences.md)**：官方 TIP 来源、保留的算法行为及数据协议差异。
6. 需要准备数据时，从头执行 **[preprocess_dvm.ipynb](preprocess_dvm.ipynb)**。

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
| `experiments.pretrained_checkpoint` | 三组实验共用的 TIP 权重 |
| `experiments.*.evaluation_output` | 各组评测目录 |
| `experiments.fug_frozen.output` | 新 FUG 训练目录 |
| `diagnostics.output` | FUG 分专家分析目录 |

`data.root` 包含 `metadata.json`，以及 train/val/test 各自的 `*_values.npy`、`*_observed.npy`、`*_manifest.csv`。values 为 float32 `[样本数,17]`，observed 为 bool；manifest 的每一行与表格数组一一对应。

图像 `.npy` 是 uint8 `[H,W,3]` RGB 像素，ResNet50 在前向中提取空间特征。Notebook 复用现有 `.npy`，缺少时从同名 JPG 转换。

完整样本协议 `raw_complete_case_train_only_v3`：关联四个尺寸后，删除任一输入字段缺失的广告，再筛选车型；按车型分层划分 40/10/50。词表和标准化统计只在训练集拟合。验证/测试出现词表外类别时，编码位置标为不可观测，不纳入评分。

## 运行

已有预处理数据与 TIP checkpoint 时，直接运行三个实验：

```bash
python evaluate.py --config configs/dvm.yaml --experiment mean
python evaluate.py --config configs/dvm.yaml --experiment tip_direct
python train.py --config configs/dvm.yaml --experiment fug_frozen
python evaluate.py --config configs/dvm.yaml --experiment fug_frozen
python diagnose_fug.py --config configs/dvm.yaml
```

重新准备共同 TIP checkpoint 时：

```bash
python prepare.py --config configs/dvm.yaml
python train.py --config configs/dvm.yaml
```

图像转换及完整数据检查在 Notebook 中执行。训练和评测目录已有内容时直接报错；重跑只需在 YAML 改为新的输出目录。

## 输出与已有结果

训练输出 `config.yaml`、`metadata.json`、`metrics/version_0/metrics.csv`、`checkpoints/best.ckpt`、`last.ckpt` 和 `profile.json`。早停与最佳权重均监控 `val/mtr`；预训练最多 500 轮，FUG 最多 100 轮。

评测输出 `metrics.json` 与 `predictions.npz`，数值报告原单位 MAE/RMSE及标准化宏平均，类别单独报告 Accuracy/Macro-F1。分专家分析另生成 `analysis.md`、`summary.csv`、`gate_by_field.csv` 和 `diagnostics.json`。

[results/legacy_fug_frozen](results/legacy_fug_frozen) 保存用户提供的旧版凸组合 FUG 诊断结果及其表格导出。当前新版 FUG 使用独立的 `fug_signed_v1` 输出目录，从共同 TIP 权重重新训练。旧版 FUG checkpoint 对应 [历史代码 f2c7bac](https://github.com/xxiiiixx/TIP-Imputation/tree/f2c7bacc605660dda7dceede7dd6bd4ce55ddaae)。
