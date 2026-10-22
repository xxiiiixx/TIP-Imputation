"""DVM 离线预处理；Notebook 与命令行共用以下步骤，不复制图像。"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import read_config
from data.dvm import CATEGORICAL, NUMERICAL


def image_relative(name):
    """官方文件名 brand$$model$$year$$color$$...jpg → 四级相对目录下同名 .npy。"""
    return str(Path(*name.split("$$")[:4], name).with_suffix(".npy"))


def encode(frames):
    """仅在 train 拟合类别词典和数值均值/样本标准差，应用到三个 split。

    返回 arrays[split]=(float32 [N,17], bool [N,17]) 及 metadata。
    顺序为 4 类别+13 数值；缺失/未见类别占位为 0，observed=False，不能当作真值。
    例：数值 z=(x-mean_train)/std_train；常数列用 std=1，不除以 0。"""
    train = frames["train"]
    categories = {c: sorted(train[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL}
    assert all(len(v) > 0 for v in categories.values()), (
        "Every field requires observed training values."
    )
    mean = train[NUMERICAL].mean()
    std = train[NUMERICAL].std(ddof=1).replace(0, 1)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    metadata = {
        "categorical": CATEGORICAL,
        "numerical": NUMERICAL,
        "categories": categories,
        "cardinalities": [len(categories[c]) for c in CATEGORICAL],
        "mean": mean.tolist(),
        "std": std.tolist(),
        "numeric_units": "original",
        "oov_counts": {},
    }
    arrays = {}
    for split, frame in frames.items():
        cats = np.stack(
            [
                frame[c]
                .astype("string")
                .map({v: i for i, v in enumerate(categories[c])})
                .to_numpy(dtype=float, na_value=np.nan)
                for c in CATEGORICAL
            ],
            1,
        )
        nums = ((frame[NUMERICAL] - mean) / std).to_numpy(float)
        x = np.concatenate([cats, nums], 1)
        observed = np.isfinite(x)
        metadata["oov_counts"][split] = {
            c: int((frame[c].notna().to_numpy() & ~observed[:, j]).sum())
            for j, c in enumerate(CATEGORICAL)
        }
        arrays[split] = (np.nan_to_num(x, nan=0).astype("float32"), observed)
    return arrays, metadata


def read_tables(raw_root):
    """读取四张原始 CSV，返回 ads/price/images/physical DataFrame 字典。

    raw_root 下须有 tables_V2.0；去除列名两侧空格，不改动字段值。
    """
    base = Path(raw_root) / "tables_V2.0"
    names = {
        "ads": "Ad_table.csv",
        "price": "Price_table.csv",
        "images": "Image_table.csv",
        "physical": "Ad_table (extra).csv",
    }
    tables = {}
    for key, name in names.items():
        frame = pd.read_csv(base / name)
        frame.columns = frame.columns.str.strip()
        tables[key] = frame
    return tables


def sample_images_per_record(images, k_max=None, seed=2022, valid_column=None):
    """每条记录最多留 k_max 张图：先保留首图，再从其余图里随机补 k_max-1 张。

    首图定义为 `drop_duplicates("Adv_ID")` 会保留的那一张（Image_table 中该 Adv_ID
    的第一行）。这样多图模式的**记录集合与 1:1 基线逐条一致**，唯一变化的变量是
    「每条记录留几张图」，否则两边的 N 不同、不可比。

    valid_column 给出时（如 "Predicted_viewpoint"），只有该列非空的行能进入补充池：
    后续 dropna 会删掉这类行，若抽进来只会让这条记录少一张图，与基线不可比。
    首图不受此限制——基线也是先留首图再 dropna，条件必须相同。

    k_max=None 表示全部保留；k_max<=1 退化为 1:1。抽样由 seed 固定，可复现。
    """
    if not k_max:
        return images
    k = int(k_max)
    if k <= 1:
        return images.drop_duplicates("Adv_ID")
    frame = images.copy()
    frame["_first"] = ~frame.duplicated("Adv_ID")
    # 参与随机排名 = 可以留的补充行（首图另行无条件保留，不占名额）。
    rankable = ~frame["_first"].to_numpy()
    if valid_column is not None:
        rankable &= frame[valid_column].notna().to_numpy()
    rng = np.random.default_rng(seed)
    frame["_rand"] = rng.random(len(frame))
    frame.loc[~rankable, "_rand"] = np.nan
    frame["_rank"] = frame.groupby("Adv_ID")["_rand"].rank(method="first")
    keep = frame["_first"].to_numpy() | (frame["_rank"] <= k - 1).to_numpy()
    return frame.loc[keep, images.columns].reset_index(drop=True)


def merge_tables(tables, minimum_model_count, multi_image=False, k_max=None, seed=2022):
    """保留 17 个输入字段均完整的广告，返回未编码表。

    默认 multi_image=False 与官方一致：每条广告只留一张图，索引为 Adv_ID。
    multi_image=True 保留每条广告最多 k_max 张图（None=全保留），索引改为
    sample_id（Adv_ID$$Image_name），并另存 Adv_ID 列；行数=图像数，不等于广告数。
    顺序：广告/价格/图像合并 → 全表 dropna → 数值转换后二次 dropna
    → 关联物理尺寸 → 删除任一输入缺失的行 → 车型数量筛选。
    这是完整样本实验协议，额外删行不同于官方；阶段计数放在 frame.attrs 中。
    不按车型补尺寸；编码/标准化仍只在训练集拟合。
    """
    ads, price, images, physical = [
        tables[k].copy() for k in ["ads", "price", "images", "physical"]
    ]
    counts_log = []

    def record(stage, data):
        # 记录实际计数，不硬编码官方广告数或车型数。
        previous = counts_log[-1]["广告数"] if counts_log else len(data)
        counts_log.append({"阶段": stage, "广告数": len(data),
                           "车型数": int(data["Genmodel_ID"].nunique()),
                           "较上步减少": previous - len(data)})

    images["Adv_ID"] = images["Image_ID"].str.split("$$", regex=False).str[:2].str.join("$$")
    if multi_image:
        images = sample_images_per_record(
            images, k_max=k_max, seed=seed, valid_column="Predicted_viewpoint"
        )
    else:
        images = images.drop_duplicates("Adv_ID")
    df = ads.merge(
        price[["Genmodel_ID", "Entry_price", "Year"]],
        left_on=["Genmodel_ID", "Reg_year"],
        right_on=["Genmodel_ID", "Year"],
    )
    record("广告与价格合并", df)
    # 官方 cell 7 包含 viewpoint；不能省掉它后声称 dropna 范围相同。
    # 多图模式下一条广告对应多行图像，左侧唯一、右侧多行 → one_to_many。
    df = df.merge(images[["Adv_ID", "Image_name", "Predicted_viewpoint"]],
                  on="Adv_ID", validate="one_to_many" if multi_image else "one_to_one")
    record("关联图像", df)

    # 官方 cell 8：检查当时整张合并表，包含尚未选择为模型输入的原始列。
    # 四个物理尺寸尚未关联，所以不会因尺寸缺失提前删除广告。
    df = df.dropna().copy()
    record("第一次清洗：合并表 dropna", df)
    df["Engine_size"] = pd.to_numeric(
        df["Engin_size"].astype("string").str.replace(r"[lL]$", "", regex=True), errors="coerce"
    )
    base_numerical = NUMERICAL[4:]
    for column in base_numerical:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    columns = ["Adv_ID"] + base_numerical + CATEGORICAL + [
        "Genmodel_ID", "Image_name", "Predicted_viewpoint"
    ]
    # 官方 cell 9：选取基础字段后再次清洗，排除例如无法转为数值的 Price。
    # 不在此按全体样本标准化；统计量仍由 encode 在 train 上拟合。
    df = df[columns].dropna().copy()
    record("第二次清洗：数值转换后 dropna", df)
    dimensions = NUMERICAL[:4]
    df = df.merge(
        physical[["Adv_ID"] + dimensions],
        on="Adv_ID",
        how="left",
        validate="many_to_one" if multi_image else "one_to_one",
    )
    for column in dimensions:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df[dimensions] = df[dimensions].mask(df[dimensions] <= 0)
    record("关联物理尺寸（非法尺寸记缺失）", df)
    # 完整样本按最终 17 个输入字段判断；空白类别、无穷数也不能作为答案。
    df[CATEGORICAL] = df[CATEGORICAL].replace(r"^\s*$", np.nan, regex=True)
    df[NUMERICAL] = df[NUMERICAL].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=CATEGORICAL + NUMERICAL).copy()
    record("完整样本清洗：17 个输入字段均非缺失", df)
    # 删除尺寸缺失行后再计数，否则保留的车型可能已不足阈值。
    # 多图模式按记录数而不是图像数筛车型，否则与官方协议不可比。
    per_record = df.drop_duplicates("Adv_ID") if multi_image else df
    counts = per_record["Genmodel_ID"].value_counts()
    df = df[df["Genmodel_ID"].isin(counts[counts >= minimum_model_count].index)].copy()
    record(f"完整样本筛选车型：至少 {minimum_model_count} 条", df)
    if df.empty:
        raise ValueError("No complete records remain; check missingness and minimum_model_count.")
    if multi_image:
        df["sample_id"] = df["Adv_ID"].astype(str) + "$$" + df["Image_name"].astype(str)
        df = df.set_index("sample_id")
        assert df.index.is_unique, "sample_id must be unique"
        df.attrs["records"] = int(df["Adv_ID"].nunique())
    else:
        df = df.set_index("Adv_ID")
        assert df.index.is_unique
    df.attrs["cleaning_counts"] = counts_log
    print(pd.DataFrame(counts_log).to_string(index=False))
    return df


def split_frames(frame, cfg):
    """按车型分层划分，返回 train/val/test 原始表；默认约 40%/10%/50%。

    第二次分层标签用 .loc[rest] 对齐打乱后的 ID，避免官方 notebook 中的顺序错配。
    Genmodel_ID 只用于分层与最低样本数筛选，不进入模型的 17 个输入字段。
    """
    if "Adv_ID" in frame.columns:
        # 多图模式：按记录划分，同一 Adv_ID 的所有图必须进同一个 split（否则泄漏）。
        records = frame.drop_duplicates("Adv_ID").set_index("Adv_ID")
        strat = records["Genmodel_ID"]
        rest, test = train_test_split(
            records.index,
            test_size=cfg["test_fraction"],
            random_state=cfg["seed"],
            stratify=strat,
        )
        train, val = train_test_split(
            rest,
            test_size=cfg["val_fraction_of_remainder"],
            random_state=cfg["seed"],
            stratify=strat.loc[rest],
        )
        return {
            s: frame[frame["Adv_ID"].isin(set(ids))].copy()
            for s, ids in [("train", train), ("val", val), ("test", test)]
        }
    rest, test = train_test_split(
        frame.index,
        test_size=cfg["test_fraction"],
        random_state=cfg["seed"],
        stratify=frame["Genmodel_ID"],
    )
    train, val = train_test_split(
        rest,
        test_size=cfg["val_fraction_of_remainder"],
        random_state=cfg["seed"],
        stratify=frame.loc[rest, "Genmodel_ID"],
    )
    return {s: frame.loc[ids] for s, ids in [("train", train), ("val", val), ("test", test)]}


def make_manifests(frames):
    """从各 split 的同一行顺序生成 sample_id,image_npy；图像路径相对 image_root。"""
    return {
        s: pd.DataFrame(
            {
                "sample_id": f.index.astype(str),
                "image_npy": f["Image_name"].map(image_relative).values,
                "adv_id": (
                    f["Adv_ID"].astype(str).values
                    if "Adv_ID" in f.columns
                    else f.index.astype(str)
                ),
            }
        )
        for s, f in frames.items()
    }


def raw_metadata(meta, multi_image=False):
    """记录原始数据协议；与官方已导出数据区分，避免混用评测结论。"""
    meta["protocol"] = (
        "raw_complete_case_train_only_v3_multi"
        if multi_image
        else "raw_complete_case_train_only_v3"
    )
    meta["notes"] = (
        "Official early dropna stages, followed by complete-case filtering over all 17 input fields including physical dimensions, then model-count filtering. Train-only encoding/normalization; validation/test OOV excluded from supervision. No label-derived filling or jitter. Correctly aligned stratification."
    )
    return meta


def raw(cfg):
    """命令行原始数据流程，与 notebook 复用相同分步函数，返回数组、索引、元数据。"""
    prep = cfg["prepare"]
    multi = bool(prep.get("multi_image", False))
    tables = read_tables(prep["raw_root"])
    frame = merge_tables(
        tables,
        prep["minimum_model_count"],
        multi_image=multi,
        k_max=prep.get("k_max"),
        seed=prep.get("seed", cfg["seed"]),
    )
    frames = split_frames(frame, prep)
    arrays, meta = encode(frames)
    meta["cleaning_counts"] = frame.attrs["cleaning_counts"]
    meta["multi_image"] = {"enabled": multi, "k_max": prep.get("k_max")}
    return arrays, make_manifests(frames), raw_metadata(meta, multi)


def save_prepared(arrays, manifests, meta, root):
    """保存各 split 的值、观测 mask、manifest 和 metadata；三组广告 ID 必须不相交。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    sets = [set(m.sample_id) for m in manifests.values()]
    assert all(sets[i].isdisjoint(sets[j]) for i in range(3) for j in range(i + 1, 3))
    if all("adv_id" in m.columns for m in manifests.values()):
        adv = [set(m["adv_id"]) for m in manifests.values()]
        assert all(
            adv[i].isdisjoint(adv[j]) for i in range(3) for j in range(i + 1, 3)
        ), "同一 Adv_ID 的多张图跨 split 会泄漏；多图模式必须按记录划分。"
    for split, (x, observed) in arrays.items():
        np.save(root / f"{split}_values.npy", x)
        np.save(root / f"{split}_observed.npy", observed)
        manifests[split].to_csv(root / f"{split}_manifest.csv", index=False)
    (root / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main():
    """命令行执行完整样本预处理；图像转换由 notebook/convert_images 单独执行。"""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dvm.yaml")
    a = p.parse_args()
    cfg = read_config(a.config)
    result = raw(cfg)
    save_prepared(*result, cfg["data"]["root"])
    print(
        json.dumps(
            {
                "root": cfg["data"]["root"],
                "protocol": result[2]["protocol"],
                "rows": {s: len(x[0]) for s, x in result[0].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

