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


def merge_tables(tables, minimum_model_count):
    """保留 17 个输入字段均完整的广告，返回以 Adv_ID 为索引的未编码表。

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
    images = images.drop_duplicates("Adv_ID")
    df = ads.merge(
        price[["Genmodel_ID", "Entry_price", "Year"]],
        left_on=["Genmodel_ID", "Reg_year"],
        right_on=["Genmodel_ID", "Year"],
    )
    record("广告与价格合并", df)
    # 官方 cell 7 包含 viewpoint；不能省掉它后声称 dropna 范围相同。
    df = df.merge(images[["Adv_ID", "Image_name", "Predicted_viewpoint"]],
                  on="Adv_ID", validate="one_to_one")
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
    df = df.merge(physical[["Adv_ID"] + dimensions], on="Adv_ID", how="left", validate="one_to_one")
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
    counts = df["Genmodel_ID"].value_counts()
    df = df[df["Genmodel_ID"].isin(counts[counts >= minimum_model_count].index)].copy()
    record(f"完整样本筛选车型：至少 {minimum_model_count} 条", df)
    if df.empty:
        raise ValueError("No complete records remain; check missingness and minimum_model_count.")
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
            }
        )
        for s, f in frames.items()
    }


def raw_metadata(meta):
    """记录原始数据协议；与官方已导出数据区分，避免混用评测结论。"""
    meta["protocol"] = "raw_complete_case_train_only_v3"
    meta["notes"] = (
        "Official early dropna stages, followed by complete-case filtering over all 17 input fields including physical dimensions, then model-count filtering. Train-only encoding/normalization; validation/test OOV excluded from supervision. No label-derived filling or jitter. Correctly aligned stratification."
    )
    return meta


def raw(cfg):
    """命令行原始数据流程，与 notebook 复用相同分步函数，返回数组、索引、元数据。"""
    tables = read_tables(cfg["prepare"]["raw_root"])
    frame = merge_tables(tables, cfg["prepare"]["minimum_model_count"])
    frames = split_frames(frame, cfg["prepare"])
    arrays, meta = encode(frames)
    meta["cleaning_counts"] = frame.attrs["cleaning_counts"]
    return arrays, make_manifests(frames), raw_metadata(meta)


def official(directory):
    """导入已存在的官方 CSV/PT，返回统一运行格式；不重新编码或标准化。

    核对 ID、图像 basename 和 13 个非物理字段；四个物理字段无法由早期 full CSV 核验。
    .pt 必须来自可信来源；此路径不能撤销官方上游的预填补/标准化，也无原单位。"""
    import torch

    base = Path(directory)
    load = lambda p: torch.load(base / p, map_location="cpu", weights_only=False)
    lengths = list(map(int, load("tabular_lengths_all_views_physical_reordered.pt")))
    assert len(lengths) == 17 and all(x > 1 for x in lengths[:4]) and lengths[4:] == [1] * 13
    arrays, manifests = {}, {}
    for split in ["train", "val", "test"]:
        x = pd.read_csv(
            base / f"dvm_features_{split}_noOH_all_views_physical_jittered_50_reordered.csv",
            header=None,
        ).to_numpy("float32")
        ids = [str(x) for x in load(f"{split}_ids_all_views.pt")]
        paths = load(f"{split}_paths_all_views.pt")
        full = pd.read_csv(
            base / f"dvm_full_features_{split}_noOH_all_views.csv", dtype={"Adv_ID": str}
        )
        assert ids == full.Adv_ID.tolist(), (
            "IDs must match full table order; length alone is insufficient."
        )
        assert [Path(p).name for p in paths] == full.Image_name.tolist()
        assert x.shape == (len(ids), 17)
        # 原 full 导出没有物理尺寸，只能交叉核对其余 13 个字段。
        idx = [
            CATEGORICAL.index(c) if c in CATEGORICAL else 4 + NUMERICAL.index(c)
            for c in CATEGORICAL + NUMERICAL[4:]
        ]
        assert np.allclose(
            x[:, idx], full[CATEGORICAL + NUMERICAL[4:]].to_numpy(float), rtol=1e-5, atol=1e-5
        )
        observed = np.isfinite(x)
        for j, k in enumerate(lengths[:4]):
            valid = x[observed[:, j], j]
            assert ((valid >= 0) & (valid < k) & (valid == np.floor(valid))).all()
        arrays[split] = (np.nan_to_num(x, nan=0), observed)
        manifests[split] = pd.DataFrame(
            {"sample_id": ids, "image_npy": [image_relative(Path(p).name) for p in paths]}
        )
    meta = {
        "categorical": CATEGORICAL,
        "numerical": NUMERICAL,
        "cardinalities": lengths[:4],
        "mean": [0.0] * 13,
        "std": [1.0] * 13,
        "numeric_units": "official_standardized_only",
        "protocol": "official_export_unverified_preprocessing",
        "notes": "Original normalization and physical imputation cannot be undone from these exports. Never label as leakage-controlled.",
    }
    return arrays, manifests, meta


def save_prepared(arrays, manifests, meta, root):
    """保存各 split 的值、观测 mask、manifest 和 metadata；三组广告 ID 必须不相交。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    sets = [set(m.sample_id) for m in manifests.values()]
    assert all(sets[i].isdisjoint(sets[j]) for i in range(3) for j in range(i + 1, 3))
    for split, (x, observed) in arrays.items():
        np.save(root / f"{split}_values.npy", x)
        np.save(root / f"{split}_observed.npy", observed)
        manifests[split].to_csv(root / f"{split}_manifest.csv", index=False)
    (root / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def main():
    """命令行执行 raw 或 official 导入；图像转换由 notebook/convert_images 单独执行。"""
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dvm.yaml")
    p.add_argument("--source", choices=["raw", "official"], default="raw")
    p.add_argument("--official-dir")
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    cfg = read_config(a.config, a.set)
    result = raw(cfg) if a.source == "raw" else official(a.official_dir)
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
