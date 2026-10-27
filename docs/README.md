# 文档索引

本项目研究：把图像-表格预训练的样本定义从「一条记录一张图」改成「一条记录一袋图」，在 DVM-CAR 上以缺失值重建 RMSE 为主指标。

研究材料在分支 `research/one-table-multi-image` 上，`main` 不新增提交。标注规则见 `plan.md` 开头：所有结论标 **[已验证] / [推测] / [待验证]**。

## 本文四份（按顺序读）

| 文件 | 回答什么 |
|---|---|
| [problem.md](<problem.md>) | 问题是什么、数据长什么样、空白在哪、三个最近邻居、不能主张的四句话 |
| [method.md](<method.md>) | 样本怎么定义、机制 M0–M4、目标函数、诊断探针、风险 |
| [matrix.md](<matrix.md>) | 文献矩阵：这篇做了什么、能不能搬、搬到哪一行代码 |
| [plan.md](<plan.md>) | S0–S10 步骤梯子、四个必做对照、中止点、与 TIP 的可比性 |

当前状态：bag 数据管线、bag 模型、评测的 bag 路径都已就位；**尚未跑过任何一次训练与评测**，现有数字都是论文的或统计的。

## 上游原文件（非本文产出，保留备查）

| 文件 | 内容 |
|---|---|
| [CODE_GUIDE.md](<CODE_GUIDE.md>) | 原仓库代码结构与模块职责 |
| [EXPERIMENTS.md](<EXPERIMENTS.md>) | 原 1:1 实验的跑法（当前不作为主基线，理由见 `plan.md` §0 与 §4） |
| [TIP_differences.md](<TIP_differences.md>) | 与官方 TIP（`87c1908`）的计算逻辑对照、有意保留的差异、数据协议 `raw_complete_case_train_only_v3` |
