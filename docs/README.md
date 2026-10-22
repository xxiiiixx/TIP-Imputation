# 文档索引

本目录保存 TIP baseline 的工程说明，以及"一条记录多张图"研究方向的调研材料。
工程说明在 `main` 上已有；调研材料在分支 `research/one-table-multi-image` 上，`main` 不新增提交。

## 工程说明（既有，未改动）

| 文件 | 内容 |
|---|---|
| [TIP_differences.md](TIP_differences.md) | 与官方 TIP（commit `87c1908`）的计算逻辑对照、有意保留的差异、数据协议 `raw_complete_case_train_only_v3` |
| [CODE_GUIDE.md](CODE_GUIDE.md) | 代码结构与模块职责 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 训练与两个评测参照的执行顺序、`metrics.json` 阅读顺序 |

## 研究材料（本分支）

| 文件 | 内容 |
|---|---|
| [survey.md](survey.md) | **先读这份**。文献综述：现有工作怎样把"一条记录 + 多张图"变成样本、有没有人处理"bag 内部分相关"、空白在哪、不能主张什么 |
| [references.md](references.md) | 全部核验过的参考文献，按主题分组；文末列核不上、勿引用的条目 |
| [evaluation.md](evaluation.md) | 五维评估：两个致命缺陷、五项评分、范式转移探测、可行性与结论 |
| [plan/bag-direction.md](plan/bag-direction.md) | 机制设计：四个候选创新点、各自的最小验证与失败判据、收敛方案 |
| [plan/roadmap.md](plan/roadmap.md) | 执行排期：E0–E6 阶段与中止门槛、四个必做对照、三档排期与命中概率、风险登记 |
| [plan/measurements.md](plan/measurements.md) | 实测：每条记录几张图、k 值对应的样本量与图像利用率 |

## 一句话结论

**官方预处理把多图压成了一图。** `Image_table` 有 1,451,784 张图、247,236 个唯一 `Adv_ID`（均值 5.87），但 `drop_duplicates(subset=['Adv_ID'])` 无条件执行，最终 176,414 条一图一表；通过完整性筛选的 1,001,875 张图里**83% 从未进入训练**（按全部图算是 88%）。TIP 的 `CLIPLoss.forward(self, out0, out1, indices=None)` 里 `labels = torch.arange(len(out0))`，第三个形参从未被引用——损失函数结构上只能表达"一条记录 ↔ 一张图"，所以它必须先丢掉多出来的图。

**空白不在"用不用多图"，在"样本怎么定义"。** 聚合谱系（mean / attention / Transformer / 条件化）已经排满，条件化聚合在医学 MIL 里已有算子（MCAT, ICCV 2021），但**几乎没有一篇把它放进对比预训练**；唯一例外是 EchoTab（arXiv:2610.13599），它让"每个测量值一个 token 去选相关视图"，但把表格当**重建目标**而不是条件输入，且明确不用对比学习。"bag 内部分相关"在噪声对应文献里被处理过，但那批方法依赖"小损失=干净"，在广告数据上会把内饰图误判为噪声。详见 [survey.md](survey.md) §6 与 §10。

## 三份文档的关系

```
survey.md      文献告诉我们空白在哪
      ↓
evaluation.md  这个空白值不值得做、风险在哪
      ↓
plan/roadmap.md  怎么做、什么时候该停
```

数据支撑在 `plan/measurements.md`，机制细节在 `plan/bag-direction.md`。
