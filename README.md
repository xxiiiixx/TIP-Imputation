# TIP-Imputation

DVM 图像—表格联合预训练与缺失值重建。一条记录 = 一个样本 = 一行表格 + 1..n 张图（`TIPBag`）；现役协议是官方的**一图一表**（`data.sample: first`），多图整袋是同一套代码的特例。

现役分支 `research/retrieval-gallery`：在 TIP 复现的基础上做**检索式补全**——到训练集的图像库里找相似车辆，用邻居的表补本记录的缺失字段。

## 阅读顺序

1. **本文件**：安装、数据、最短运行路径。
2. **[docs/README.md](docs/README.md)**：文档索引与当前进度。
3. **[docs/CODE_GUIDE.md](docs/CODE_GUIDE.md)**：代码地图、张量形状、信息流、损失。
4. **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**：跑法、命令行覆盖项、输出怎么读。
5. **[docs/TIP_differences.md](docs/TIP_differences.md)**：与官方 `87c1908` 的逐项差异。
6. 需要重建预处理产物时，从头执行 **[prepare_tip.py](prepare_tip.py)**（复刻官方 notebook）。

## 安装

Python 3.12，依赖在 `requirements.txt`：PyTorch 2.5.1、torchvision 0.20.1、Lightning 2.5.0.post0。

```bash
pip install -r requirements.txt
```

默认单设备（批内负样本要求单卡）、128×128 图像、`data.batch_size: 256`——**按记录数计**，不是按图像数。显存不足时调这个数。

## 数据与路径

路径全在 `configs/tip_repro.yaml`（与 `configs/base.yaml` 深合并；base 放共用超参）。

| 配置项 | 用途 |
|---|---|
| `prepare.raw_root` | 原始 DVM，含 `tables_V2.0/` |
| `data.root` | 预处理产物 `dvm_tip`：表格、观测 Mask、manifest、metadata |
| `data.image_root` | 图像目录；`data.image_format` 取 `jpg`（默认，直接解码 JPG）/ `npy` / `auto` |
| `data.sample` | 袋里装几张：`first`（现役，= 官方一图一表）/ `all` / `random` |
| `output` | 预训练输出目录 |
| `experiments.pretrained_checkpoint` | 评测默认权重（命令行 `--checkpoint` 可覆盖） |

`data.root` 下有 `metadata.json` 与 train/val/test 各一份 `*_values.npy`（float32 `[行数,17]`）、`*_observed.npy`（bool）、`*_manifest.csv`。**manifest 一行 = 一张图**；一图一表协议下每行就是一条记录。

数据协议 `dvm_tip_official`：复刻官方 notebook 的清洗链——先挂图像全表 dropna、一图一记录取首行、物理尺寸同车型填补并 ±50 抖动、按车型分层 40/10/50。计数 train 70,565 / val 17,642 / test 88,207，286 个车型。词表与标准化统计只在训练集拟合。

多图协议（`dvm_multi_v1`）与完整样本协议（`dvm_complete_v3`）的产物已归档到服务器 `DVM/archive/`，对应配置 `configs/dvm.yaml` 保留但不再用于对齐论文。

## 运行

```bash
# 1) 预处理（只跑一次；产物目录已存在会报错）
python prepare_tip.py --raw-root $R/data --output $R/data/dvm_tip

# 2) 预训练（按 val/mtr 早停，patience 50）
python train.py --config configs/tip_repro.yaml

# 3) 评测（与论文同栏必须用 mcar）
python evaluate.py --config configs/tip_repro.yaml --experiment tip_direct \
    --split test --mechanism mcar --mask-rate 0.5
python evaluate.py --config configs/tip_repro.yaml --experiment mean \
    --split test --mechanism mcar --mask-rate 0.5

# 4) 检索库
python build_gallery.py --config configs/tip_repro.yaml \
    --checkpoint $R/runs/tip_repro/checkpoints/best.ckpt --split train
```

`--mechanism mcar` 按 cell 无放回抽样，等价于官方的 RVM，**对齐论文表格用这一档**。`--mechanism paper`（类别整列遮、连续按 σ 遮）是本项目的旧口径，只有归档结果用过，不要拿它比论文。输出目录已存在会直接报错，重跑请换目录。

## 输出

- 训练：`config.yaml`、`metadata.json`、`metrics/metrics.csv`、`checkpoints/best.ckpt` 与 `last.ckpt`、`profile.json`。best 与早停都看 `val/mtr`。
- 评测：`metrics.json`、`predictions.npz`、`config.yaml`。数值报原单位 MAE/RMSE，跨字段汇总报论文口径 `numerical_paper_standardized`（`sqrt(mean(MSE))`），类别单独报 Accuracy/Macro-F1，两者不合成跨量纲指标。
- 检索库：`feat_visual.npy` / `feat_itc.npy` / `sample_ids.npy` / `adv_ids.npy` / `genmodel.npy` / `metadata.json`，两种表示都是 fp16 且不预归一化。
