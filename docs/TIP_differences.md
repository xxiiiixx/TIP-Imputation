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
| 总损失 | 三项算术平均 | `TipModel3Loss.py` |
| 优化 | Adam 3e-4、wd=1.5e-6、10 epoch warmup、cosine 到训练上限 | `config_dvm_TIP.yaml`、`utils/utils.py` |
| 验证 | 用干净表格（非 30% 替换版） | 官方 `original_im` / `original_tab` |

对应文件：`models/tipbag.py`、`models/blocks.py`、`models/losses.py`、`data/dvm.py`。

## 有意保留的差异

| 项目 | 当前实现与理由 | 影响 |
|---|---|---|
| 样本粒度 | **一条记录一个样本**：一行表格 + 该记录 1..k_max 张图装袋，表格在 batch 里只出现一次（官方逐行 1:1） | ITC 的负样本是记录不是图；`data.sample: first` 时与官方逐位等价 |
| 选图 | 首图必留（正是官方 `drop_duplicates("Adv_ID")` 会留的那张）+ 从 `Predicted_viewpoint` 非空的行里随机补到 `k_max` | 记录集合与单图基线逐条一致，唯一变量是留几张 |
| 工程 | 单 YAML（`base.yaml` 深合并）、CSVLogger、单设备；删除 Hydra/WandB 与其他数据集入口 | 批内负对范围由单设备 batch 决定 |
| 随机采样 | NumPy 无放回字段采样；负采样按向量化 multinomial 整批抽 | 分布与数量相同，随机数消费顺序不同 |
| 空 Mask | 某类型无监督单元时该类型损失记 0 | 避免空集合除零，非空归约与官方一致 |
| 选模 | 按 `val/mtr` 存 best、早停 patience 50，保留 last | 实际轮数取决于验证重建曲线，上限 500 |
| 数据统计 | 词表、均值、样本标准差只在 train 拟合 | 隔离验证/测试信息，OOV 单独计数 |
| 完整样本 | 关联四个尺寸后删除任一输入字段缺失的广告，再按车型样本量筛选 | 改变样本与车型分布；目标值仍来自原始观测 |
| 四个尺寸 | 不按车型预填、不加抖动 | 不把人为尺寸当成填补真值 |
| 划分 | 保留 40/10/50 车型分层，第二次分层标签按打乱后的 ID 对齐；**同一 `Adv_ID` 的所有图进同一 split** | 修正官方 notebook 的顺序错配，同时避免跨 split 泄漏 |
| 图像读取 | 默认直接解码同名 JPG（`data.image_format: jpg`）；`npy` 为可选加速 | 每张 npy 约 270 KB、61 万张约 162 GB，磁盘紧张时不转 |
| 类别数 | 文件层面记 283（论文原文口径），本地未单独数过 | 影响类别解码基数，不影响连续字段 RMSE |
| 缺失机制 | 多一个 `--mechanism paper`：类别字段整列遮、连续字段按 σ 逐单元遮 | 只有这个口径能对上论文 Table 2 的 0.3899 / 0.4651 / 0.5055 |

数据协议名称 `raw_complete_case_train_only_v3_multi`。划分允许同一车型出现在不同 split，属样本级泛化评测；历史源码与数据处理修订见 Git 历史。
