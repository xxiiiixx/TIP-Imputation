# TIP 来源与当前差异

源码依据为 [siyi-wind/TIP，commit 87c1908](https://github.com/siyi-wind/TIP/tree/87c19085843314262ccc077a86ebb3368d903727)。原版已经使用 Lightning，本项目提取 DVM 核心并迁移到 Lightning 2.5.0.post0。

## 保留的计算逻辑

| 模块 | 当前行为 | 官方对应 |
|---|---|---|
| 图像 | ResNet50，预训练阶段随机初始化且可训练，使用空间网格 | `models/Tip_utils/Tip_pretraining.py` |
| 表格 | 类别 offset 共享词表、数值 Linear、CLS/MSK/列 embedding | 同上及 `models/Tip_utils/Transformer.py` |
| 交互 | 表格/融合各四层，512 维、8 heads；融合 self-attention→cross-attention→FFN | `Transformer.py` |
| Mask | 隐藏字段作为 key 时屏蔽其他 query，保留自己的对角连接 | `Transformer.py` |
| ITC | 归一化投影、双向 CE 各 0.5、温度 0.1 | `utils/clip_loss.py` |
| ITM | B 正对+2B 困难负对，批内相似度采样 | `models/Tips/TipModel3Loss.py` |
| MTR | 全局类别 softmax 的 `-log(p+1e-8)`，数值 MSE，类别/数值分别归约后平均 | `utils/reconstruct_loss.py` |
| 总损失 | 默认三项算术平均 | `TipModel3Loss.py` |
| 优化 | Adam 3e-4、wd=1.5e-6、10 epoch warmup、cosine 至训练上限 | `configs/config_dvm_TIP.yaml`、`utils/utils.py` |

本次 FUG 调整保持 `models/tip.py`、`models/blocks.py`、`models/losses.py` 和 `data/dvm.py` 的计算逻辑。原多模态重建头属于冻结的 TIP。

## 有意保留的差异

| 项目 | 当前实现与理由 | 影响 |
|---|---|---|
| 工程 | 单 YAML、CSVLogger、单设备；删除 Hydra/WandB 和其他数据集入口 | 代码路径更短；批内负对范围由单设备 batch 决定 |
| 随机采样 | NumPy 无放回字段采样、向量化 multinomial 负采样 | 保持分布及数量，随机数消费顺序不同 |
| 空 Mask | 某一类型无监督单元时该类型损失记为 0 | 避免空集合除零，非空归约与官方一致 |
| 选模 | 按 val/mtr 保存 best 和早停，保留 last | 实际轮数取决于验证重建曲线，最多 500 轮 |
| 数据统计 | 类别词表、数值均值及样本标准差仅在 train 拟合 | 隔离验证/测试信息，OOV 单独记录 |
| 完整样本 | 关联四尺寸后删除任一输入缺失的广告，再按车型样本量筛选 | 改变样本及车型分布；目标均来自原始观测 |
| 四个尺寸 | 不按车型预填、不加随机抖动 | 避免把人为尺寸当成填补真值 |
| 数据划分 | 保留 40/10/50 车型分层比例，第二次分层标签按打乱后的 ID 对齐 | 修正标签顺序错位，划分按当前协议重建 |
| 图像加速 | 逐图 uint8 HWC RGB `.npy`，训练仍执行 ResNet50 | 节省 JPEG 解码，不缓存池化视觉特征 |
| FUG 后训练 | 固定 TIP，训练表格头与分类型外推门控 | 项目新增方法，与 TIP 预训练分离 |

FUG 的 Adam lr=1e-4、weight_decay=0、无调度借鉴官方 DVM Evaluator 实际返回的优化器设置。官方下游是分类；本项目后训练优化遮盖字段的重建，训练上限 100、早停 patience=10、min_delta=1e-4。

数据协议名称为 `raw_complete_case_train_only_v3`。当前划分允许同一车型出现在不同 split，属于样本级泛化评测。历史源码与数据处理修订记录均保存在 Git 历史。
