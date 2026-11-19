# 与官方 TIP 的差异

源码依据：[siyi-wind/TIP，commit 87c1908](https://github.com/siyi-wind/TIP/tree/87c19085843314262ccc077a86ebb3368d903727)。

## 保持一致的算法部分

| 模块 | 当前行为 | 官方对应 |
|---|---|---|
| 图像 | ResNet50，预训练期随机初始化可训练，保留 4×4 空间网格 | `models/Tip_utils/Tip_pretraining.py` |
| 表格 | 类别 offset 共享词表、数值 Linear、CLS/MSK/列 embedding | 同上及 `Transformer.py` |
| 交互 | 表格、融合各四层，512 维、8 heads；self→cross→FFN | `Transformer.py` |
| Mask | 隐藏字段作 key 时屏蔽其他 query，只保留自己的对角连接 | `Transformer.py` |
| ITC | 归一化投影、双向 CE 各 0.5、温度 0.1；`labels = arange` | `utils/clip_loss.py` |
| ITM | B 正对 + 2B 困难负对，按批内相似度采样 | `models/Tips/TipModel3Loss.py` |
| MTR | 全局类别 softmax 的 `-log(p+1e-8)`、数值 MSE，两类分别归约再平均 | `utils/reconstruct_loss.py` |
| 总损失 | 三项算术平均（各 1/3） | `TipModel3Loss.py` |
| 优化 | Adam 3e-4、wd=1.5e-6、10 epoch warmup、cosine 到训练上限 | `config_dvm_TIP.yaml`、`utils/utils.py` |
| 验证 | 用干净表格（非 30% 替换版） | 官方 `original_im` / `original_tab` |

对应文件：`models/tipbag.py`、`models/blocks.py`、`models/losses.py`、`data/dvm.py`。

## 数据协议

现役 `dvm_tip`（`prepare_tip.py`，协议名 `dvm_tip_official`）逐条复刻官方 `data/create_dvm_dataset.ipynb`：先 merge 图像再全表 dropna、一图一记录取 `Image_table.csv` 首行、物理尺寸用同车型首个有效值填补后 ±50 抖动（seed 2022）、40/10/50 分层切分。清洗各阶段计数与官方一致：224,724 → 209,035 → 184,562 → 183,825 → 176,414；切分 70,565 / 17,642 / 88,207。

旧的多图协议（`dvm_multi_v1`）与完整样本协议（`dvm_complete_v3`）已归档到服务器 `DVM/archive/`，不再用于对齐论文。

## 有意保留的差异

| 项目 | 当前实现与理由 | 影响 |
|---|---|---|
| 归一化 | 词表与均值/标准差**只在 train 拟合**；官方在筛车型前的全量 184,562 行上算 z-score（含 val/test） | 有系统性偏差；我们不复刻这个泄漏，正文需说明 |
| 类别词典 | 在最终 176,414 行上拟合；官方在筛车型前拟合 | 无 OOV，维度一致；不影响指标 |
| 物理尺寸 | 复刻官方的同车型填补 + ±50 抖动；仍有 271 个格子连车型内都无有效值，用列中位数兜底（官方 inner join 会静默丢行） | 保留全部记录，计数与官方一致 |
| 类别数 | **286**（按代码计数；论文正文写 283） | 不影响连续字段 RMSE |
| 选模 | 按 `val/mtr` 存 best、早停 patience 50；官方固定 500 epoch | 实际轮数不同，最优点的选择方式不同 |
| 划分成员 | 同样的 40/10/50 分层与 seed，但 sklearn 的 tie-break 可能让成员与官方不完全相同 | 计数一致；逐条成员未必一致 |
| 随机采样 | NumPy 无放回字段采样；负采样按向量化 multinomial 整批抽 | 分布与数量相同，随机数消费顺序不同 |
| 空 Mask | 某类型无监督单元时该类型损失记 0 | 避免空集合除零，非空归约与官方一致 |
| 工程 | 单 YAML（`base.yaml` 深合并）、CSVLogger、单设备；删除 Hydra/WandB 与其他数据集入口 | 批内负对范围由单设备 batch 决定 |
| 图像读取 | 默认直接解码同名 JPG（`data.image_format: jpg`）；`npy` 为可选加速 | 每张 npy 约 270 KB，磁盘紧张时不转 |
| 缺失机制 | `mcar` 即官方的 RVM（逐 cell 无放回）；另有自定义 `paper` 口径，仅历史结果使用 | 与论文对比必须用 `mcar` |

评测口径：论文报的是 13 个连续字段各自在被遮单元上的 MSE 取平均后开方（`sqrt(mean(MSE))`），对应 `metrics.json` 的 `numerical_paper_standardized`，可直接与论文表格对比；`numerical_macro_standardized` 是 `mean(sqrt(MSE))`，恒小于论文口径，不要混用。
