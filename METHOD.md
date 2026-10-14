# 保留的填补路线

本轮不更改上一轮方法设计。先以 TIP 三损失预训练，再在相同初始化与预算下进行填补适配。

## TIP 与去图像对照

`stage=pretrain, method=tip` 使用 ITC、ITM、MTR 三项平均。`stage=impute, method=tip` 仅使用 MTR；`method=tabular` 使用同一表格编码器与重建头，前向不读取图像。后者是从多模态 TIP 热启动的去图像适配消融，不是从头单模态预训练基线；仍保留未使用的图像参数，不能据此声称参数更少。

所有适配方法使用相同 mask、未强增强的 resize 图像、优化器及训练预算。类别/数值各自归约后等权平均，数值标准化只在训练集拟合。

## 字段效用门控原型 FUG

`models/imputer.py` 保留既有两个专家与一个小门控。表格 token 为 $t_j$，融合图像后的 token 为 $u_j$，当前行缺失比例为 $r$：

$$g_j=\sigma(\mathrm{MLP}([t_j,u_j,u_j-t_j,r])).$$

表格专家与多模态专家共享主编码器，分别输出类别分布 $p_T,p_M$ 与数值 $\mu_T,\mu_M$：

$$p=(1-g)p_T+gp_M,\qquad \hat x=(1-g)\mu_T+g\mu_M.$$

门控只接触隐藏后的表示和 mask，不读取真值。训练时用两专家的逐单元误差构造停止梯度的软目标：

$$q_j=\sigma(\operatorname{stopgrad}(\ell_{T,j}-\ell_{M,j})/\tau).$$

既有损失为 $L=L_{mix}+0.5L_{experts}+0.1L_{utility}$，其中 $L_{utility}$ 是门控 logits 与 $q$ 的 BCE；各项按类别/数值分别归约。`gate.shuffle_probability=0.25` 保留既有循环错配操作；设 0 即关闭。固定权重、无效用监督、无专家辅助监督均通过 YAML 原有键控制。

此软目标不等于概率校准，也没有 MNAR 可识别性或优于最佳专家的理论保证。增加一个重建头及小 MLP，ResNet 仍只调用一次。近期相关工作的重复风险尚未完全排除，FUG 只是可证伪候选，不能写成已经成立的新颖贡献。

本轮仅交付理解代码所需的方法说明，不附带上一轮完整文献报告、实验日志或临时诊断工具。
