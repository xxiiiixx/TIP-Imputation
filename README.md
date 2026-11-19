# TIP-Imputation

DVM 图像—表格联合预训练与缺失值重建。一条记录 = 一个样本 = 一行表格 + 1..k_max 张图（`TIPBag`，见 `models/tipbag.py`）；官方一图一表就是 `data.sample: first` + 单图产物的同一套代码。

两个评测参照：

| 实验名 | 行为 | 需要训练 |
|---|---|---|
| `mean` | 数值用训练集均值，类别用训练集众数 | 否 |
| `tip_direct` | 预训练模型直接重建被遮盖字段（整袋进模型） | 否 |

## 阅读顺序

1. **本文件**：安装、数据、最短运行路径。
2. **[docs/README.md](docs/README.md)**：研究文档索引（problem / method / matrix / plan）。
3. **[docs/CODE_GUIDE.md](docs/CODE_GUIDE.md)**：代码地图、张量形状、信息流、损失。
4. **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)**：跑法、命令行覆盖项、输出怎么读。
5. **[docs/TIP_differences.md](docs/TIP_differences.md)**：与官方 `87c1908` 的逐项差异。
6. 需要重建预处理产物时，从头执行 **[preprocess_dvm.ipynb](preprocess_dvm.ipynb)**。

## 安装

Python 3.12，依赖在 `requirements.txt`：PyTorch 2.5.1、torchvision 0.20.1、Lightning 2.5.0.post0。

```bash
pip install -r requirements.txt
```

默认单设备（批内负样本要求单卡）、128×128 图像、`data.batch_size: 256`——**按记录数计**，不是按图像数；一步大约 256×3.63 ≈ 930 张图。显存不足时调这个数。

## 数据与路径

路径全在 `configs/dvm.yaml`（与 `configs/base.yaml` 深合并；base 放共用超参）。

| 配置项 | 用途 |
|---|---|
| `prepare.raw_root` | 原始 DVM，含 `tables_V2.0/` |
| `prepare.k_max` | 每条记录最多留几张图（默认 4：覆盖 61.4% 的图像） |
| `data.root` | 预处理产物：表格、观测 Mask、manifest、metadata |
| `data.image_root` | 图像目录；`data.image_format` 取 `jpg`（默认，直接解码 300×300 JPG）/ `npy` / `auto` |
| `data.sample` | 袋里装几张：`all` 全装 / `first` 只装首图（= 官方口径）/ `random` 每步随机一张 |
| `output` | 预训练输出目录 |
| `experiments.pretrained_checkpoint` | 评测默认权重（命令行 `--checkpoint` 可覆盖） |

`data.root` 下有 `metadata.json` 与 train/val/test 各一份 `*_values.npy`（float32 `[行数,17]`）、`*_observed.npy`（bool）、`*_manifest.csv`。**manifest 一行 = 一张图**，`sample_id` 是 `Adv_ID$$Image_name`；同一记录的多行共享同一份表格特征，装袋时按 `adv_id` 合并、表格只取首行。

不转 `.npy` 也能训练：每张 `300×300` 的 npy 约 270 KB，61 万张约 162 GB；直接读 JPG 只多花解码时间。

数据协议 `raw_complete_case_train_only_v3_multi`：关联四个尺寸后删除任一输入字段缺失的广告，按 `minimum_model_count` 筛车型，每条记录留首图 + 随机补到 `k_max` 张，按车型分层 40/10/50 划分（同一 `Adv_ID` 的所有图进同一个 split）。词表与标准化统计只在训练集拟合；词表外类别标为不可观测，不纳入评分。

## 运行

```bash
# 1) 预处理（只跑一次；产物由 k_max 决定）
python prepare.py --config configs/dvm.yaml

# 2) 预训练（500 epoch，按 val/mtr 早停；短跑试通用覆盖参数）
python train.py --config configs/dvm.yaml
python train.py --config configs/dvm.yaml --max-epochs 20 --warmup-epochs 2 --limit-val-batches 20 --output $RUN/smoke

# 3) 评测
python evaluate.py --config configs/dvm.yaml --experiment mean
python evaluate.py --config configs/dvm.yaml --experiment tip_direct \
    --checkpoint $RUN/checkpoints/best.ckpt
```

`--mechanism paper` 才是论文 Table 2 的口径（类别字段整列遮掉、只评连续字段）；默认 `mcar` 遮全部 17 个字段，比它低是正常的。输出目录已存在会直接报错，重跑请换目录。

## 输出

- 训练：`config.yaml`、`metadata.json`、`metrics/metrics.csv`、`checkpoints/best.ckpt` 与 `last.ckpt`、`profile.json`。best 与早停都看 `val/mtr`。
- 评测：`metrics.json`、`predictions.npz`、`config.yaml`。数值报原单位 MAE/RMSE，跨字段汇总报论文口径 `numerical_paper_standardized`（`sqrt(mean(MSE))`），类别单独报 Accuracy/Macro-F1，两者不合成跨量纲指标。
