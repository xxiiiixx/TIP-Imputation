"""按 TIP 官方协议（ECCV 2024）生成 DVM 一图一表数据集。

对齐依据：github.com/siyi-wind/TIP 的 `data/create_dvm_dataset.ipynb`。
行筛选、切分、物理尺寸填补与抖动逐条复刻，目标计数：
    总 176,414 / train 70,565 / val 17,642 / test 88,207，286 个车型。

与官方的**有意偏离**（写进 metadata，正文也要说明）：
- 归一化改为只在 train 上拟合（官方在原表全量上算 z-score，含 val/test）；
  官方对 4 个物理维度还另有"按 split 各自标准化"的口径，这里统一为 train。
- 类别词典在最终 176,414 行上拟合（官方在筛车型前的 184,562 行上拟合），
  这样做不到 OOV，维度也不必依赖已删除的行。

复刻的部分（不要"优化"掉，否则与论文数字不可比）：
- 一图一记录 = Image_table.csv 中该 Adv_ID 的第一行（非正视图、不随机）
- 先 merge 图像再全表 dropna
- 物理尺寸用同车型其他条目的首个有效值填补，再 ±50 抖动（seed 2022）
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from prepare import encode, image_relative, read_tables
from data.dvm import CATEGORICAL

DIMENSIONS = ["Wheelbase", "Length", "Width", "Height"]
BASE_CONTINUOUS = ["Adv_year", "Adv_month", "Reg_year", "Runned_Miles", "Price",
                   "Seat_num", "Door_num", "Entry_price", "Engine_size"]
CATEGORICAL_WITH_ID = CATEGORICAL + ["Genmodel_ID"]
PHYSICAL_MANUAL = {"69_36": {"Wheelbase": 2612}, "29_20": {"Wheelbase": 2788}}


def _strip(frame):
    frame = frame.copy()
    frame.columns = frame.columns.str.strip()
    return frame


def fill_physical(physical, seed=2022, jitter=50):
    """同车型其他条目的首个有效值填补，再逐值加 ±jitter 抖动。

    官方用 `apply(axis=1)` 逐行回查整张表，是 O(N²)；这里先按车型聚合出
    "首个有效值"，再 map 回去，结果等价但只需一遍扫描。
    """
    frame = _strip(physical).rename(columns={"Genmodel_ID": "Genmodel_ID"})
    for model, values in PHYSICAL_MANUAL.items():
        for column, value in values.items():
            frame.loc[frame["Genmodel_ID"] == model, column] = value

    for column in DIMENSIONS:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        frame[column] = numeric.where(numeric > 0)

    for column in DIMENSIONS:
        first = (frame.loc[frame[column].notna()]
                      .drop_duplicates("Genmodel_ID")
                      .set_index("Genmodel_ID")[column])
        frame[column] = frame[column].fillna(frame["Genmodel_ID"].map(first))

    rng = np.random.default_rng(seed)
    for column in DIMENSIONS:
        frame[column] = frame[column] + rng.integers(-jitter, jitter + 1, size=len(frame))
    return frame


def build_frame(raw_root, minimum_model_count=100, seed=2022):
    tables = read_tables(raw_root)
    ads, price, images = tables["ads"].copy(), tables["price"].copy(), tables["images"].copy()
    counts_log = []

    def record(stage, data):
        previous = counts_log[-1]["广告数"] if counts_log else len(data)
        counts_log.append({"阶段": stage, "广告数": len(data),
                           "车型数": int(data["Genmodel_ID"].nunique()),
                           "较上步减少": previous - len(data)})

    images["Adv_ID"] = images["Image_ID"].str.split("$$", regex=False).str[:2].str.join("$$")
    # 官方：keep='first'，即 Image_table.csv 中该 Adv_ID 的第一行。
    images = images.drop_duplicates("Adv_ID")
    record("图像取首图", images)

    frame = ads.merge(price[["Genmodel_ID", "Entry_price", "Year"]],
                      left_on=["Genmodel_ID", "Reg_year"], right_on=["Genmodel_ID", "Year"])
    record("广告与价格合并", frame)
    frame = frame.merge(images[["Adv_ID", "Image_name", "Predicted_viewpoint"]],
                        on="Adv_ID", validate="one_to_one")
    record("关联图像", frame)

    frame = frame.dropna().copy()
    record("合并表 dropna", frame)

    frame["Engine_size"] = pd.to_numeric(
        frame["Engin_size"].astype("string").str.replace(r"[lL]$", "", regex=True), errors="coerce")
    for column in ("Runned_Miles", "Price"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame[["Adv_ID", "Image_name", "Predicted_viewpoint"] + BASE_CONTINUOUS + CATEGORICAL_WITH_ID]
    frame = frame.dropna().copy()
    record("数值转换后 dropna", frame)

    physical = fill_physical(tables["physical"], seed=seed)
    frame = frame.merge(physical[["Adv_ID"] + DIMENSIONS], on="Adv_ID", how="left", validate="one_to_one")
    # 官方此处 assert 无缺失（其 inner join 会静默丢行）；我们保留全部记录，
    # 用该列全局中位数补最后几个连车型内都无有效值的格子，并记录数量。
    residual = int(frame[DIMENSIONS].isna().sum().sum())
    for column in DIMENSIONS:
        frame[column] = frame[column].fillna(frame[column].median())
    if frame[DIMENSIONS].isna().any().any():
        raise ValueError("物理尺寸仍无法补齐。")
    record("关联已填补并抖动的物理尺寸", frame)

    counts = frame["Genmodel_ID"].value_counts()
    frame = frame[frame["Genmodel_ID"].isin(counts[counts >= minimum_model_count].index)].copy()
    record(f"筛选车型：至少 {minimum_model_count} 条", frame)

    frame.attrs["cleaning_counts"] = counts_log
    return frame.reset_index(drop=True), counts_log, residual


def split_frame(frame, seed=2022, test_fraction=0.5, val_fraction=0.2):
    records = frame.drop_duplicates("Adv_ID").set_index("Adv_ID")
    strat = records["Genmodel_ID"]
    rest, test = train_test_split(records.index, test_size=test_fraction,
                                  random_state=seed, stratify=strat)
    train, val = train_test_split(rest, test_size=val_fraction,
                                  random_state=seed, stratify=strat.loc[rest])
    return {name: frame[frame["Adv_ID"].isin(set(ids))].copy()
            for name, ids in [("train", train), ("val", val), ("test", test)]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-root", default="/backup01/caiwang/TIP/DVM/data")
    p.add_argument("--output", required=True)
    p.add_argument("--minimum-model-count", type=int, default=100)
    p.add_argument("--seed", type=int, default=2022)
    a = p.parse_args()

    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=False)

    frame, counts, physical_median_fills = build_frame(a.raw_root, a.minimum_model_count, a.seed)
    splits = split_frame(frame, a.seed)
    arrays, metadata = encode(splits)

    labels = {c: i for i, c in enumerate(sorted(frame["Genmodel_ID"].unique()))}
    for name, part in splits.items():
        values, observed = arrays[name]
        np.save(root / f"{name}_values.npy", values)
        np.save(root / f"{name}_observed.npy", observed)
        part.assign(sample_id=part["Adv_ID"].astype(str),
                    image_npy=part["Image_name"].map(image_relative)
                    ).rename(columns={"Adv_ID": "adv_id"})[
            ["sample_id", "adv_id", "Image_name", "image_npy", "Predicted_viewpoint", "Genmodel_ID"]
        ].to_csv(root / f"{name}_manifest.csv", index=False)
        print(f"{name}: {len(part)} 条记录")

    metadata.update({
        "protocol": "dvm_tip_official",
        "labels": labels,
        "notes": ("复刻 TIP（ECCV 2024）的 DVM 协议：一图一记录（Image_table 首行）、"
                  "物理尺寸同车型填补并 ±50 抖动、40/10/50 分层切分。"
                  "有意偏离：归一化只在 train 拟合（官方在全量上算）；"
                  "类别词典在最终 176,414 行上拟合（官方在筛车型前拟合）；"
                  "物理尺寸有 {n} 个格子连车型内都无有效值，用该列中位数兜底"
                  "（官方 inner join 会丢弃这些行）。".format(n=physical_median_fills)),
        "cleaning_counts": counts,
    })
    (root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "inspection.json").write_text(json.dumps({
        "records": {k: int(len(v)) for k, v in splits.items()},
        "classes": len(labels),
        "cleaning_counts": counts,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"总数 {len(frame)}，类别数 {len(labels)}，输出 {root}")


if __name__ == "__main__":
    main()
