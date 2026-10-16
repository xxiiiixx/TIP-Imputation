# 保留的填补路线

本轮不更改上一轮方法设计。先以 TIP 三损失预训练，再在相同初始化与预算下进行填补适配。

## 当前六组对照

保留 mean、TIP 直接填补、TIP 全部微调、TIP 冻结主干与 FUG，新增固定整个 TIP 的 FUG（fug_frozen），命令和路径设置见 [EXPERIMENTS.md](EXPERIMENTS.md)。既有其他消融能力暂不安排实验。

`stage=pretrain, method=tip` 使用 ITC、ITM、MTR 三项平均。TIP 全量/冻结适配都只用 MTR；冻结组只更新预训练已有重建头，主干及 BN 状态固定。原 `fug` 仍全量适配，以 TIP 全量微调为主要对照；新增固定 TIP 的组见下文。

四个适配组从相同预训练权重开始，使用相同 mask、resize 图像和独立 adaptation 超参：默认 Adam lr=1e-4、wd=0、无 warmup/调度、最多 100 轮、val/mtr 早停 patience=10。优化器设置参考官方分类下游实际执行代码，不称为官方填补协议。数值标准化只在训练集拟合。

## 字段效用门控原型 FUG

`models/imputer.py` 保留既有两个专家与一个小门控。表格 token 为 $t_j$，融合图像后的 token 为 $u_j$，当前行缺失比例为 $r$：

$$g_j=\sigma(\mathrm{MLP}([t_j,u_j,u_j-t_j,r])).$$

表格专家与多模态专家共享主编码器，分别输出类别分布 $p_T,p_M$ 与数值 $\mu_T,\mu_M$：

$$p=(1-g)p_T+gp_M,\qquad \hat x=(1-g)\mu_T+g\mu_M.$$

门控只接触隐藏后的表示和 mask，不读取真值。训练时用两专家的逐单元误差构造停止梯度的软目标：

$$q_j=\sigma(\operatorname{stopgrad}(\ell_{T,j}-\ell_{M,j})/\tau).$$

既有损失为 $L=L_{mix}+0.5L_{experts}+0.1L_{utility}$，其中 $L_{utility}$ 是门控 logits 与 $q$ 的 BCE；各项按类别/数值分别归约。模型既有 `gate.shuffle_probability=0.25` 默认值保留；本轮命名 FUG 实验通过 `experiments.fug_shuffle_probability=0.0` 关闭错配，全量版与 TIP 全量微调比较，冻结版与 TIP 直接填补比较，不同时引入错配增强。

此软目标不等于概率校准，也没有 MNAR 可识别性或优于最佳专家的理论保证。增加一个重建头及小 MLP，ResNet 仍只调用一次。近期相关工作的重复风险尚未完全排除，FUG 只是可证伪候选，不能写成已经成立的新颖贡献。

本轮仅交付理解代码所需的方法说明，不附带上一轮完整文献报告、实验日志或临时诊断工具。


## 新增：固定 TIP 的 FUG

只在 FUG 子类内启用 `gate.freeze_pretrained`：固定原 TIP 的全部编码器、原多模态重建头及其 BN/Dropout 状态，只训练表格专家头和门控。不修改 TIP 类、TIP 冻结实验或原 FUG 全量实验。两个 FUG 组的初始化规则、损失、权重和适配超参相同。

冻结多模态专家的辅助误差是无梯度项，保留它以维持既有损失公式及权重；混合重建和效用监督仍能训练新增模块。主要与 TIP 直接填补比较补充机制的收益，同时与 FUG 全量组比较整体微调的作用。仅优于 TIP 直接填补仍不能证明收益完全来自门控，需要后续有针对性的机制验证。


