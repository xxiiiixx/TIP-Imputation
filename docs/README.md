# 文档索引

一句话：把图像-表格预训练的样本定义从「一条记录一张图」改成「一条记录一袋图」，主指标是 DVM-CAR 的缺失值重建 RMSE。

研究材料在分支 `research/one-table-multi-image` 上，`main` 不新增提交。数字后面的 `[已验]` 表示读过代码、跑过脚本或抄自论文；`[待测]` 表示还要上服务器。

## 本文五份（按顺序读）

| 文件 | 回答什么 |
|---|---|
| [problem.md](<problem.md>) | 问题是什么、数据长什么样、空白在哪、三个最近邻居、不能主张的四句话 |
| [method.md](<method.md>) | 样本怎么定义、机制 M0–M4、目标函数、诊断探针、风险 |
| [matrix.md](<matrix.md>) | 文献矩阵：这篇做了什么、能不能搬、搬到哪一行代码 |
| [plan.md](<plan.md>) | 现在的位置、主表口径、三个假设、步骤表、中止点、已有结果 |
| [results.md](<results.md>) | 实验数据：四行主表、字段级降幅、与训练日志的矛盾、待跑清单 |

## 现在到哪了

- 代码：一条记录一个 bag，`TIPBag` 是唯一模型；`data.sample: first` + 单图产物就是官方一图一表口径。
- 已跑：S1 视角统计；三档 20 epoch 对照与补全 RMSE；三臂 500 epoch 长跑进行中。
- 未跑：S2 损失形式、S4 等图像对照、S6 条件化聚合、S9 网格、S10 第二数据集。

## 上游原文件（非本文产出，保留备查）

| 文件 | 内容 |
|---|---|
| [CODE_GUIDE.md](<CODE_GUIDE.md>) | 原仓库代码结构与模块职责 |
| [EXPERIMENTS.md](<EXPERIMENTS.md>) | 跑法：预处理、训练、评测的命令顺序（单图口径用 `--sample first`） |
| [TIP_differences.md](<TIP_differences.md>) | 与官方 TIP（`87c1908`）的计算逻辑对照、有意保留的差异、数据协议 `raw_complete_case_train_only_v3` |
