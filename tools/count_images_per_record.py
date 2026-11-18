"""P0.1 统计：每条表格记录（Adv_ID）对应几张图。只读，不改任何数据。

回答两个问题：
1) 原始 `Image_table` 里，每个 `Adv_ID` 平均/分位数上有几张图；
2) 按 `prepare.py` 的完整样本筛选后（会进入训练的那批广告），还剩几张图。

第 2 个才是关键：原始均值 5.87 是全集数字，筛选会砍掉一部分广告，均值会变。

用法（在能读到原始表的机器上跑，训练环境即可）：

    python tools/count_images_per_record.py --raw-root /backup01/caiwang/TIP/DVM/data
    python tools/count_images_per_record.py --raw-root /backup01/caiwang/TIP/DVM/data --json p0_1.json

判据（与 docs/plan/roadmap.md §5 一致）：
    筛选后均值 >= 2 且「>= 2 张图」的记录占比 >= 20% → 继续；
    否则停，方向不成立。
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# 允许从任意工作目录调用：把仓库根（本文件 tools/ 的上一级）放进 sys.path，
# 否则 `python /abs/path/tools/count_images_per_record.py` 会因为找不到 prepare.py
# 而报 "No module named 'prepare'"——那不是缺依赖，是没在仓库根目录下运行。
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def images_per_record(raw_root):
    """读 Image_table，返回每个 Adv_ID 的图像数（Series，index=Adv_ID）。

    与 prepare.py 构造 Adv_ID 的方式一致：Image_ID 用 "$$" 切分后取前两段。
    """
    base = Path(raw_root) / "tables_V2.0"
    images = pd.read_csv(base / "Image_table.csv")
    images.columns = images.columns.str.strip()
    images["Adv_ID"] = images["Image_ID"].str.split("$$", regex=False).str[:2].str.join("$$")
    return images.groupby("Adv_ID").size()


def describe(per_record, label):
    """把一个「每记录图像数」序列压成一行统计，避免在报告里堆数字。"""
    counts = per_record.to_numpy()
    total = int(counts.sum())
    n = int(len(counts))
    q = {str(p): round(float(pd.Series(counts).quantile(p)), 3) for p in (0.5, 0.9, 0.99)}
    return {
        "口径": label,
        "记录数": n,
        "图像总数": total,
        "均值": round(total / n, 3) if n else 0.0,
        "中位数": q["0.5"],
        "p90": q["0.9"],
        "p99": q["0.99"],
        "最大": int(counts.max()) if n else 0,
        ">=2 张的记录占比": round(float((counts >= 2).mean()), 4) if n else 0.0,
        ">=4 张的记录占比": round(float((counts >= 4).mean()), 4) if n else 0.0,
        "只取 1 张会丢掉的图像占比": round(float(1 - n / total), 4) if total else 0.0,
    }


def capped_coverage(per_record, k_max):
    """取每条记录最多 k_max 张时，能覆盖全部图像的多大比例。"""
    counts = per_record.to_numpy()
    total = counts.sum()
    if not total:
        return 0.0
    return round(float(sum(min(c, k_max) for c in counts) / total), 4)


def main():
    p = argparse.ArgumentParser(description="统计 DVM 每条记录的图像数（只读）")
    p.add_argument("--raw-root", required=True, help="含 tables_V2.0/ 的原始 DVM 根目录")
    p.add_argument(
        "--minimum-model-count",
        type=int,
        default=100,
        help="与 configs/dvm.yaml 的 prepare.minimum_model_count 保持一致",
    )
    p.add_argument("--json", default=None, help="把结果写成 JSON 的路径（可选）")
    a = p.parse_args()

    per_all = images_per_record(a.raw_root)
    rows = [describe(per_all, "全部出现过的 Adv_ID")]

    # 复用 prepare.py 的筛选逻辑，拿到「完整样本 + 车型样本量筛选」后剩下的 Adv_ID。
    # 注意：merge_tables 内部会对 Image_table 按 Adv_ID 去重，但那只影响保留哪张图，
    # 不影响哪些 Adv_ID 存活，所以拿到的 id 集合是正确的。
    try:
        from prepare import merge_tables, read_tables
    except ModuleNotFoundError as exc:
        if exc.name == "prepare":
            raise SystemExit(
                f"找不到 prepare.py：已把仓库根 {REPO_ROOT} 加进 sys.path 仍然没找到，"
                "说明这个脚本不在 TIP-Imputation 仓库里（tools/ 的上一级必须有 prepare.py）。"
            ) from exc
        raise SystemExit(
            f"缺少依赖 `{exc.name}`。本脚本要复用 prepare.py，需要训练环境的依赖："
            "torch、albumentations、pytorch_lightning、scikit-learn、pandas。\n"
            "请在能跑 train.py 的那个 conda/venv 里执行。"
        ) from exc
    except Exception as exc:  # 其它导入期错误（版本不兼容等）原样抛出原因
        raise SystemExit(f"导入 prepare.py 失败：{exc}") from exc

    frame = merge_tables(read_tables(a.raw_root), a.minimum_model_count)
    kept = per_all.reindex(frame.index).fillna(0).astype(int)
    rows.append(describe(kept, f"完整样本筛选后（minimum_model_count={a.minimum_model_count}）"))

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    print()

    kept_counts = kept.to_numpy()
    mean_kept = float(kept_counts.sum() / len(kept_counts)) if len(kept_counts) else 0.0
    share2 = float((kept_counts >= 2).mean()) if len(kept_counts) else 0.0
    verdict = "继续 P0.2" if (mean_kept >= 2 and share2 >= 0.20) else "停：多图不足，方向不成立"

    print(f"筛选后均值 = {mean_kept:.3f}，>=2 张占比 = {share2:.2%}")
    print(f"k_max=2/4/8 时覆盖的图像比例 = "
          f"{capped_coverage(kept, 2)} / {capped_coverage(kept, 4)} / {capped_coverage(kept, 8)}")
    print(f"判定：{verdict}")

    if a.json:
        Path(a.json).write_text(
            json.dumps(
                {
                    "raw_root": str(a.raw_root),
                    "minimum_model_count": a.minimum_model_count,
                    "rows": rows,
                    "coverage_k2": capped_coverage(kept, 2),
                    "coverage_k4": capped_coverage(kept, 4),
                    "coverage_k8": capped_coverage(kept, 8),
                    "verdict": verdict,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"已写入 {a.json}")


if __name__ == "__main__":
    main()
