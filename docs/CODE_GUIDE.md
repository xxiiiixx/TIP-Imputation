# 主要代码与方法阅读指南

## 1. 先读数据，再读前向，最后读训练入口

| 顺序 | 文件 / 主要函数 | 负责什么 |
|---|---|---|
| 1 | `configs/base.yaml` + `configs/tip_repro.yaml` | 共用超参在 base（`sample: first`，即官方一图一表口径）；`tip_repro.yaml` 只写差异（`dvm_tip` 数据根、批大小、输出目录）。`dvm.yaml` 是多图协议的历史配置，数据与结果已归档 |
| 2 | `prepare.py`、`preprocess_dvm.ipynb` | CSV 关联、完整样本清洗、划分、训练集编码及图像索引 |
| 3 | `data/dvm.py`（共享管线）+ `data/tipbag_data.py`（唯一数据集） | 取图/增强/三种 Mask/输入与目标分离都写在 `dvm.py` 的模块级函数里；`TIPBagDataset` 按记录装袋后复用它们。没有逐行数据集 |
| 4 | `models/blocks.py` | 特征 token、表格 Transformer、跨模态 Transformer、重建头 |
| 5 | `models/tipbag.py`：`TIPBag` | 唯一模型：图像编码 → bag 池化 → 与表格做 ITC/ITM/MTR；`predict_bag` 是评测唯一前向 |
| 6 | `models/losses.py` | 每单元损失、按类别/数值分别归约、对比损失及 ITM 负采样 |
| 7 | `common.py`、`train.py` | 配置解析、初始化/续训、Lightning 和 CSV 日志 |
| 8 | `evaluate.py`、`tipbag_eval.py` | 统一 Mask 评测与 `mean` / `tip_direct` 两个参照；评测只有一种粒度（一条记录一个样本），`--sample first` 时就是官方一图一表口径 |
| 9 | `build_gallery.py` | 把某个 split 的图编码成检索库：`--per-record first`（协议指定的一张）或 `all`（该广告的全部视角）；同时产出 `visual`（ResNet 池化 2048 维）与 `itc`（对比投影）两种表示，只读 checkpoint，不训练 |
| 10 | `retrieve_impute.py` | 后处理检索补全：图像召回 → 可见字段重排 → 反距离加权融合，产出逐 k 的预测与指标 |
| 11 | `build_neighbors.py`、`data/evidence_data.py`、`models/evidence.py` | M6 证据路线：缓存每条记录的邻居、把邻居编码成 token、残差式修正头（已暂停，见 `docs/plan.md`） |
| 12 | `train_evidence.py`、`evaluate_evidence.py` | 证据模型的训练与评测；支持冻结/解冻融合层、邻居 dropout、cosine 退火 |

`tools/inspect_data.py` 是 Notebook 复用的数据准备函数，`tools/inspect_viewpoints.py` 是视角结构的诊断脚本。模型与评测不依赖 Hydra、WandB 或注册表。

`tests/` 是不需要 torch 的回归测试（`python -m unittest discover -s tests -v`）：守住"评测只剩 bag 一种粒度"与"模型只有 `TIPBag` 一套框架"这两条，防止 `--images`、逐行数据集或单图分支悄悄回来。

## 2. 数据与 TIP

记 B 为批大小、C=4 为类别字段数、N=13 为数值字段数、K 为四个词典基数之和、D=512。

- `image [B,3,128,128]` 经 ResNet50 得到 `[B,2048,4,4]` 空间特征。
- `input [B,17]` 经表格编码器得到 `t [B,18,D]`，首个 token 为 CLS。
- 跨模态编码器使用表格 token 查询视觉网格，输出 `u [B,18,D]`。
- `TabularPredictor` 输出类别 logits `[B,C,K]` 和标准化数值 `[B,N,1]`。

一个 batch 长这样（batch=2，袋内最多 4 张）：

```text
images [2,4,3,128,128]   第一行 4 张图；第二行只有 2 张，后两格是补齐位
bag    [2,4]             [[T,T,T,T],[T,T,F,F]]  False 的位置不编码、不参与池化
input  [2,17]            表格只有一份，不随图数重复
```

`natural` 表示无可用答案的位置，`mask` 表示有答案但人工遮盖的位置，`missing=natural|mask` 表示模型不可见位置。Dataset 对隐藏输入清零，编码器用 MSK token 替换；`target` 的真值只交给损失和离线评测。

训练 Mask 在每行已观测字段中无放回采样；评测 MCAR Mask 在全部已观测单元中固定种子采样。因此两个评测实验需要使用同一份 evaluation 配置。

## 3. 信息流

TIP 只有一个前向路径：表格与图像联合编码后由共享重建头输出预测。

```text
image → ResNet50 → f [B,2048,4,4]
values,missing → 表格编码器 → t [B,18,D]
t, f → 跨模态编码器 → u [B,18,D]
u → TabularPredictor → 类别 logits [B,C,K]、数值 [B,N,1]
```

表格编码器对隐藏字段的处理是官方的关键设计：隐藏值先置 0 再嵌入，随后整个 token 被 MSK 替换；注意力中缺失字段不能作为其他 query 的 key，但保留自己的对角连接（`models/blocks.py` 的 `TabularTransformerEncoder.forward`）。

## 4. 损失

类别单元损失为 `-log(softmax(logits)[target]+1e-8)`（全局类别空间，按 `cat_offsets` 定位），数值为标准化 MSE。两类各自在人工遮盖位置求均值，再取二者平均，记为 MTR。

预训练总损失为 ITC、ITM、MTR 三项按 `loss.weights` 加权后除以权重之和；默认三项等权，即算术平均。

- ITC：图像投影与表格 CLS 投影归一化后做双向交叉熵，各 0.5，温度 0.1。
- ITM：B 个正对与 2B 个困难负对做二分类，负样本由批内 ITC 相似度采样。
- MTR：只在 `mask=True`（有真值的人工遮盖位置）上监督，自然缺失不参与。

仅当类别或数值类型没有监督单元时，该类型损失记为 0，避免除零；非空时归约方式与官方一致。

## 5. 训练与加载

`train.py` 调用 `TIPBag.pretrain_loss`，保留 ITC/ITM/MTR。best 与早停都监控验证集 `val/mtr`。

`common.read_config` 读取顶层配置用于预训练；`common.experiment_config` 在此基础上解析评测实验的输出目录与 checkpoint（`mean` 走常数基线，`tip_direct` 走 TIP checkpoint）。

`common.load_model` 按 checkpoint 保存的 cfg 重建模型，严格加载 state_dict 和预处理词典。直接编辑当前 YAML 的模型维度不会改变已经训练好的 checkpoint。
