# 主要代码与方法阅读指南

## 1. 先读数据，再读前向，最后读训练入口

| 顺序 | 文件 / 主要函数 | 负责什么 |
|---|---|---|
| 1 | `configs/dvm.yaml` | 所有路径、三组实验、预训练/后训练超参 |
| 2 | `prepare.py`、`preprocess_dvm.ipynb` | CSV 关联、完整样本清洗、划分、训练集编码及图像索引 |
| 3 | `data/dvm.py`：`DVMDataset.__getitem__` | 逐图读取、训练视图、三种 Mask 和输入/目标分离 |
| 4 | `models/blocks.py` | 特征 token、表格 Transformer、跨模态 Transformer、共享重建头 |
| 5 | `models/tip.py`：`forward`、`pretrain_loss` | TIP 直接重建以及 ITC/ITM/MTR 预训练 |
| 6 | `models/losses.py` | 每单元损失、按类别/数值分别归约、对比损失及 ITM 负采样 |
| 7 | `models/imputer.py`：`FrozenGatedTIP` | 固定 TIP、两专家、分类型门控、联合重建损失 |
| 8 | `common.py`、`train.py` | 实验配置解析、初始化/续训、Lightning 和 CSV 日志 |
| 9 | `evaluate.py`、`diagnose_fug.py` | 统一 Mask 评测、两专家与融合的字段分析 |

`tools/convert_images.py` 和 `tools/inspect_data.py` 是 Notebook 复用的数据准备函数。模型与评测不依赖 Hydra、WandB 或注册表。

## 2. 数据与 TIP

记 B 为批大小、C=4 为类别字段数、N=13 为数值字段数、K 为四个词典基数之和、D=512。

- `image [B,3,128,128]` 经 ResNet50 得到 `[B,2048,4,4]` 空间特征。
- `input [B,17]` 经表格编码器得到 `t [B,18,D]`，首个 token 为 CLS。
- 跨模态编码器使用表格 token 查询视觉网格，输出 `u [B,18,D]`。
- `TabularPredictor` 输出类别 logits `[B,C,K]` 和标准化数值 `[B,N,1]`。

`natural` 表示无可用答案的位置，`mask` 表示有答案但人工遮盖的位置，`missing=natural|mask` 表示模型不可见位置。Dataset 对隐藏输入清零，编码器用 MSK token 替换；`target` 的真值只交给损失和离线评测。

训练 Mask 在每行已观测字段中无放回采样；评测 MCAR Mask 在全部已观测单元中固定种子采样。因此三组评测需要使用同一 evaluation 配置。

## 3. 冻结 FUG 的信息流

固定的 TIP 产生表格 token t、多模态 token u 和多模态预测 b。新增表格头对 t 输出 a；两种门控只输出融合系数，不重新预测完整目标。

数值门控输入：

\[
s_j=[t_j,u_j,u_j-t_j,r,a_j,b_j,a_j-b_j].
\]

其中 r 是样本缺失比例。维度为 3D+4=1540；a/b 均为标准化值。类别门控输入为 `[t_j,u_j,u_j-t_j,r,softmax(a_j),softmax(b_j)]`，维度为 3D+1+2K。各类型内部共享门控，各字段凭输入产生自己的系数。

两个门控均为 `Linear(input,256) → GELU → Linear(256,64) → GELU → Linear(64,1)`，然后：

\[
\beta_j=2\tanh(g(s_j)).
\]

数值融合：

\[
\hat y_j=b_j+\beta_j(a_j-b_j).
\]

类别在 logits 上采用同一公式，由损失函数或推理概率计算执行 softmax。全局类别空间保持不变。beta=0 使用 TIP，beta=1 使用表格专家，负值或大于 1 时外推；beta 不解释为可靠性概率。

第一层为线性时，`u-t` 与 `t,u` 在信息上冗余，保留这一输入延续现有 FUG 表征接口。数值门控 411,009 参数，类别门控参数量取决于 K；隐藏维度集中在 YAML。

## 4. 损失与梯度

类别单元损失仍为官方 `-log(softmax(logits)[target]+1e-8)`，数值为标准化 MSE。两类各自在人工遮盖位置求均值，再取二者平均，记为 MTR。

\[
\mathcal L=\operatorname{MTR}(\hat y,y)+0.25\operatorname{MTR}(a,y).
\]

- 两个门控只由最终融合 MTR 更新。
- 表格头同时接受融合 MTR 与表格辅助 MTR。
- 门控输入中的 a 做 detach，避免通过“改变门控输入”的间接路径训练表格头；融合公式中的 a 保留梯度。
- 原 TIP 在 no_grad 下产生 t/u/b，所有参数固定，各模块保持 eval，BN buffer 不随训练改变。
- 门控末层权重和偏置为零，初始 beta=0；此时表格头的更新来自辅助项，门控末层仍能获得融合梯度。

数值单元对 beta 的梯度为：

\[
\frac{\partial L}{\partial\beta}=2(a-b)(b+\beta(a-b)-y).
\]

梯度同时利用误差方向和专家差异。旧版的误差差值 sigmoid/BCE 监督已移除；旧辅助项中多模态重建损失因 TIP 固定而是常量，也已移除。原旧表格项的有效权重是 `0.5/2=0.25`，当前直接保留该系数。

有界外推扩展的是预测表达范围：当 a=b 时修正为零；当差异很小时，有限系数只能产生有限改动。系数来自可见上下文，不从预测时的真实答案反算。

## 5. 训练与加载

预训练调用 TIP 的 `pretrain_loss`，保留 ITC/ITM/MTR。命名 `fug_frozen` 调用子类 `impute_loss`，使用独立 adaptation 优化设置。

`train.py` 从共同 TIP checkpoint 严格加载 TIP 权重，再把原重建头复制给表格头。只将 requires_grad=True 的参数送入 Adam；best 与早停监控融合 `val/mtr`。

`common.load_model` 按 checkpoint 保存的 cfg 重建模型，严格加载 state_dict 和预处理词典。直接编辑当前 YAML 的门控维度不会改变已经训练好的 checkpoint。旧版 FUG 使用单 sigmoid 门控和概率混合，新版使用两个 tanh 门控和 logits 融合；对应权重分别由其代码版本加载。
