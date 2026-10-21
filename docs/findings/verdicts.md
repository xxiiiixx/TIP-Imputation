# 五条候选判断的裁决

> 这份文档把调研期间提出的五条判断逐条对照各自的推翻条件,给出结论与依据。
> 依据全部来自本分支已提交的文档与代码行号,不新增实证;凡是必须靠服务器实测才能定的
> (batch 内同组碰撞率、DVM 的簇大小分布)一律记为「不确定」并写明缺什么数据。

| # | 判断(短名) | 结论 | 一句话理由 |
|---|-------------|------|-----------|
| 1 | 官方多图配对 | **推翻** | 官方 notebook 对 `Adv_ID` 无条件去重,1,451,784 张图只用 176,414 张 |
| 2 | 同记录图被判负 | **支持(限损失实现层面)** | 正样本标签恒为 `arange`,传入的行标签从未使用;但官方数据 k=1,无实例 |
| 3 | 本地实现一对一 | **支持** | `prepare.py` 按 `Adv_ID` 去重 + `validate="one_to_one"` |
| 4 | 文献空白成立 | **支持(限已核实范围)** | 42 篇核实文献 + TIP 的 53 条引用逐条过,无一条把一表多图写进目标 |
| 5 | 值得做 | **不确定** | 结构上空缺真实、成本低,但收益要靠 k=5 预实验测,且被 TGV/Rand1LH 抢解释 |

---

## 1. 官方多图配对 → 推翻

**原判断**:官方 DVM 主配置用 `*_all_views` 特征与 `*_all_views.pt` 图像路径,同一 `Adv_ID` 的多张视角图共享同一行表格特征。

**推翻条件**:唯一 `Adv_ID` 数 == 样本数,或图像路径与表格行并非按 `Adv_ID` 对齐。

**读数**

- 官方 `data/create_dvm_dataset.ipynb` 的 `image_data.drop_duplicates(subset=['Adv_ID'], inplace=True)` 与 `if front_view_only:` **同级、零缩进**,两个分支都执行;`_all_views` 只控制是否把 `Predicted_viewpoint == 0` 之外的行也保留下来,是文件名后缀,不是「一记录多行」。
- 同一 notebook 的 `assert data_df["Adv_ID"].is_unique` 有执行、未报错。
- `Image_table` 1,451,784 张图 / 247,236 个唯一 `Adv_ID` → 最终 176,414 条样本(40.0% / 10.0% / 50.0% 划分)。

**结论**:k = 1,推翻。`_all_views` 表达了「不限视角」,没有表达「一表多图」。

> 依据:`docs/findings/pairing-evidence.md` §2、§6;`docs/findings/images-per-record.md` §1。

**影响**:论文动机不能再写成「官方把同广告的图各占一行」。改成:官方为了一对一目标,从 1,451,784 张里只用了 176,414 张(丢弃约 88%),要用上其余图像就得先有能表达多图的训练目标。

## 2. 同记录图被判负 → 支持(限损失实现层面)

**原判断**:ITC 与 ITM 按行内 `i == j` 构造正样本、其余全负,同记录的其他行被当作负样本。

**推翻条件**:实现中对同记录的样本做了排除或归为正样本。

**读数**

- 官方 `utils/clip_loss.py`:`labels = torch.arange(len(out0), device=out0.device)`,`forward(self, out0, out1, indices=None)` 的第三个参数**函数体从未引用**。`TipModel3Loss.py` 里 `self.criterion_train_itc(z0, z1, y)` 确实把 `y` 传了进去,但落地无效——所谓「官方支持传入行标签」只是接口残留。
- 本地同型实现在 `models/losses.py:7-13`,`labels = torch.arange(len(image))`。
- ITM:`models/losses.py:43-52` 用 `wt = (logits.softmax(1) + 1e-4).fill_diagonal_(0)` 后 `multinomial` 采困难负样本,`models/tip.py:57-66` 标签为 `cat([ones(B), zeros(2B)])`——若 batch 内有同记录的图,它们会因相似度高而被优先采成负样本;官方 k=1 数据里没有这种行,故不触发。
- 但官方数据 k=1(见第 1 条),batch 内不存在同记录的第二张图,机制无实例。

**结论**:实现层面支持(确实是行级一对一、且困难负采样会优先抓同组),数据层面无对象。这也是为什么本地/官方都「看不到」该现象。

**缺什么**:batch 内同组碰撞率需要真实划分数据统计(逐行 iid 采样时约为 (k−1)/(N−1),k = 5.87、N ≈ 88,000 时约 5.5×10⁻⁵;仅当同记录被采进同一 batch 时才上升到可测水平)。

> 依据:`docs/findings/pairing-evidence.md` §3、§7。

## 3. 本地实现一对一 → 支持

**原判断**:本地数据准备对 `Image_table` 按 `Adv_ID` 去重,使每条记录只留一张图。

**推翻条件**:本地保留了同 `Adv_ID` 多图,或 loader 中同记录多图共存。

**读数**

- `prepare.py:105-106`:`images["Adv_ID"] = images["Image_ID"].str.split("$$").str[:2].str.join("$$")` 之后 `drop_duplicates("Adv_ID")`。
- `prepare.py:114-115`:与表格合并时 `validate="one_to_one"`——若有多图会直接抛异常。
- `data/dvm.py:97-137`:样本即 manifest 行,`self.image_indices = np.arange(len(self.x))`,一图一行。

**结论**:支持。本地与官方预处理一致,不存在本地特有的偏差。

**影响**:所有本地实验(含 `evaluation.image: shuffle` 反事实开关)都在 k=1 条件下,"看不到一表多图"是数据决定的,不是复现出错。

> 依据:`docs/findings/pairing-evidence.md` §1、§4。

## 4. 文献空白成立 → 支持(限已核实范围)

**原判断**:图像-表格预训练文献中尚无人显式建模「一条表格记录对应多张图像」的多正样本关系。

**推翻条件**:检索到 2023-2026 年已发表工作显式处理一表多图并报告收益。

**读数**

- TIP 的 53 条引用逐条归类,无一条主题是一表多图或多正样本(`docs/lit/c_image_tabular.md`)。
- 最接近的三条:ViTa(MedIA 2025, arXiv:2504.13037)承认多切片但用平均池化消灭;TGV(WACV 2026, arXiv:2503.14998)承认「同图多视角」这层结构,但改用跨记录按表格相似度重配对;MaMA(IPMI 2025, arXiv:2409.18119)把多视角当正样本,但只做图-文、每步多采一张。
- 检索式 `abs:"multiple images" AND abs:"tabular"` 为 0;Europe PMC `"image-tabular" AND "multiple images"` 只 1 条不相关。
- 多正样本目标本身成熟(SupCon `L_out` 2004.11362、MIL-NCE 1912.06430、MAFA 2312.06112 等 12 篇),但无一用在图像-表格预训练上。

**结论**:在已核实的 42 篇 + 53 条引用范围内支持。措辞只能是「未检索到」,不能写「首次」。

> 依据:`docs/lit/a_false_negatives.md`、`docs/lit/c_image_tabular.md`、`docs/lit/b_multiview_medical.md`。

## 5. 值得做 → 不确定

**原判断**:把一表多图建模为多正样本能带来可测收益,成本低,与 STiL 等同期工作不冲突。

**推翻条件**:收益已被现有方法取得;或错误负样本占比极低(<1%)使收益可忽略;或与同期工作实质重复。

**读数**

- 结构上空缺真实(第 4 条),数据早已具备(DVM 有 5.87 图/广告),改动集中在数据准备与几行损失(`docs/research-report.md` §5.2–§5.3),成本低。
- 与 STiL 不冲突:STiL 只改监督信号(1%/10% 标注 + DCC/CGPL/PGLS),配对仍是样本级,全文没有一条涉及同记录图互为正样本。
- 但三条推翻条件都没被排除:①照搬官方 176,414 行时 k=1,效应为 0;②重新引入多图后,碰撞率可能仍低到测不出(见第 2 条的 5.5×10⁻⁵);③TGV(跨记录相似配对)与 Rand1LH(每步随机采一正样本)可能把增益解释掉。
- 五维评分:Higher 6 / Faster 4 / Stronger 7 / Cheaper 8;四条致命缺陷与防御见 `docs/idea-evaluation.md`。

**结论**:不确定。判定只能靠实验:在 CAMELYON17(k 固定 5)上先跑小规模预实验,若相对 mean/attention pooling 与 Rand1LH 的提升 < 1 个点,则放弃性能卖点、改为鲁棒性卖点。

**缺什么**:服务器上重新预处理的 k>1 数据、固定编码器的同预算对照。

> 依据:`docs/research-report.md` §5、§6;`docs/idea-evaluation.md`。

---

## 对后续做法的影响(汇总)

1. 论文动机重写为「一对一目标丢弃了 88% 的图像」,不是「官方配错了」。
2. 实验必须在重新引入多图的 k>1 数据上做,官方 176,414 行上做不出差异。
3. 基线必须包含 pooling(ViTa 式)、1:1 随机单图(Rand1LH/官方做法)、TGV 式跨记录配对——否则增益会被归因为「数据变多」。
4. 措辞回避「首次」,改为「在已有检索范围内未见」。
