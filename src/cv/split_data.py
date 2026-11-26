"""TASK-CV-01: Stratified Group Split of H&M Catalog by `product_code` (85% / 7.5% / 7.5%).

Prevents visual color-variant leakage between train, validation (dev), and test (final) sets
by ensuring all `article_id`s sharing the same 7-digit `product_code` stay in the same split.
Also verifies image file existence (`has_image`) on disk under `data/raw/hm/images`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session
from src.utils.config import get_model_config, get_paths_config
from src.utils.seed import seed_everything

SPLIT_OUTPUT_COLUMNS: list[str] = [
    "article_id",
    "product_code",
    "prod_name",
    "detector_class",
    "product_type_name",
    "colour_group_name",
    "graphical_appearance_name",
    "index_group_name",
    "detail_desc",
    "image_rel_path",
    "has_image",
    "split",
]


def assign_stratified_product_code_splits(
    df_articles: pd.DataFrame,
    train_ratio: float = 0.85,
    val_ratio: float = 0.075,
    test_ratio: float = 0.075,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically assign `train` / `val` / `test` splits grouped by `product_code`.

    Stratifies by each `product_code`'s modal `detector_class` (alphabetical tie-break)
    and uses deterministic largest-remainder quota tracking so overall split ratios
    stay accurate even on small strata.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")
    if df_articles.empty:
        raise ValueError("Cannot split an empty articles DataFrame.")

    required = {"article_id", "product_code", "detector_class"}
    missing = required - set(df_articles.columns)
    if missing:
        raise ValueError(f"Missing required columns for splitting: {missing}")

    work = df_articles.copy()
    work["article_id"] = work["article_id"].astype(str)
    work["product_code"] = work["product_code"].astype(str)
    work["detector_class"] = work["detector_class"].fillna("other").astype(str)

    # Determine deterministic primary detector_class per product_code
    group_counts = (
        work.groupby(["product_code", "detector_class"], sort=True)
        .size()
        .reset_index(name="cnt")
        .sort_values(["product_code", "cnt", "detector_class"], ascending=[True, False, True])
    )
    pcode_meta = (
        group_counts.drop_duplicates(subset=["product_code"], keep="first")
        .sort_values(["detector_class", "product_code"], ascending=[True, True])
        .reset_index(drop=True)
    )

    rng = np.random.default_rng(seed)
    pcode_to_split: dict[str, str] = {}

    # Track cumulative fractional quotas across strata for exact global proportions
    cum_total = 0
    cum_val = 0
    cum_test = 0

    for det_cls, grp in pcode_meta.groupby("detector_class", sort=True):
        codes = sorted(grp["product_code"].tolist())
        perm_idx = rng.permutation(len(codes))
        shuffled = [codes[i] for i in perm_idx]

        m = len(shuffled)
        cum_total += m
        target_val_cum = round(cum_total * val_ratio)
        target_test_cum = round(cum_total * test_ratio)

        n_val = max(0, min(m, target_val_cum - cum_val))
        n_test = max(0, min(m - n_val, target_test_cum - cum_test))
        n_train = m - n_val - n_test

        # Ensure train gets remainder; update cumulative counts
        cum_val += n_val
        cum_test += n_test

        for c in shuffled[:n_val]:
            pcode_to_split[c] = "val"
        for c in shuffled[n_val : n_val + n_test]:
            pcode_to_split[c] = "test"
        for c in shuffled[n_val + n_test : n_val + n_test + n_train]:
            pcode_to_split[c] = "train"

    work["split"] = work["product_code"].map(pcode_to_split)
    validate_split_integrity(work)
    return work


def validate_split_integrity(df_split: pd.DataFrame, expected_rows: int | None = None) -> None:
    """Assert zero null keys and zero `product_code` or `article_id` overlap across splits."""
    if expected_rows is not None and len(df_split) != expected_rows:
        raise AssertionError(f"Expected {expected_rows} rows, got {len(df_split)}.")

    for col in ("article_id", "product_code", "split"):
        if df_split[col].isna().any() or (df_split[col].astype(str).str.strip() == "").any():
            raise AssertionError(f"Column '{col}' contains null or empty values.")

    valid_splits = {"train", "val", "test"}
    observed_splits = set(df_split["split"].unique())
    if not observed_splits.issubset(valid_splits):
        raise AssertionError(f"Unexpected split labels: {observed_splits - valid_splits}")

    split_pcodes = {
        s: set(df_split.loc[df_split["split"] == s, "product_code"]) for s in valid_splits
    }
    split_articles = {
        s: set(df_split.loc[df_split["split"] == s, "article_id"]) for s in valid_splits
    }

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        p_overlap = split_pcodes[a] & split_pcodes[b]
        a_overlap = split_articles[a] & split_articles[b]
        if p_overlap:
            raise AssertionError(f"product_code overlap between {a} and {b}: {len(p_overlap)}")
        if a_overlap:
            raise AssertionError(f"article_id overlap between {a} and {b}: {len(a_overlap)}")


def run_hm_catalog_split(
    smoke_test: bool = False,
    seed: int | None = None,
    spark: Any = None,
) -> dict[str, Any]:
    """Read `silver/articles`, check `has_image`, split by `product_code`, and save Parquet + summary JSON."""
    t_start = time.perf_counter()
    if seed is None:
        seed = int(get_model_config().get("seed", 42))
    seed_everything(seed)

    paths = get_paths_config()
    images_dir = Path(paths["raw"]["images_dir"])
    prod_split_path = Path(paths["splits"]["hm_product_split"])
    prod_report_path = Path(paths["reports"]["tables_dir"]) / "hm_split_summary.json"

    if smoke_test:
        smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
        silver_articles_path = str(smoke_base / "silver" / "articles")
        out_parquet_path = smoke_base / "splits" / "hm_split_v1.parquet"
        out_report_path = Path(paths["reports"]["tables_dir"]) / "hm_split_summary_smoke.json"
        if out_parquet_path.resolve() == prod_split_path.resolve():
            raise ValueError("Safety violation: smoke split cannot overwrite production split path.")
        expected_rows = None
    else:
        silver_articles_path = str(paths["lakehouse"]["silver"]["articles"])
        out_parquet_path = prod_split_path
        out_report_path = prod_report_path
        expected_rows = 105542

    own_spark = spark is None
    if own_spark:
        spark = build_spark_session("CV01_Split_Data")

    try:
        cols_to_read = [c for c in SPLIT_OUTPUT_COLUMNS if c not in ("has_image", "split")]
        df_pdf = spark.read.format("delta").load(silver_articles_path).select(*cols_to_read).toPandas()
    finally:
        if own_spark:
            spark.stop()

    # Verify image file existence on disk
    rel_paths = df_pdf["image_rel_path"].astype(str).tolist()
    df_pdf["has_image"] = [(images_dir / rel).is_file() for rel in rel_paths]

    df_split = assign_stratified_product_code_splits(
        df_pdf,
        train_ratio=0.85,
        val_ratio=0.075,
        test_ratio=0.075,
        seed=seed,
    )
    validate_split_integrity(df_split, expected_rows=expected_rows)
    df_split = df_split[SPLIT_OUTPUT_COLUMNS]

    out_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df_split.to_parquet(out_parquet_path, index=False)

    # Build summary statistics
    split_stats: dict[str, Any] = {}
    total_articles = int(len(df_split))
    total_pcodes = int(df_split["product_code"].nunique())
    total_with_images = int(df_split["has_image"].sum())

    for split_name in ("train", "val", "test"):
        sub = df_split[df_split["split"] == split_name]
        n_art = int(len(sub))
        n_pcode = int(sub["product_code"].nunique())
        n_img = int(sub["has_image"].sum())
        cls_counts = {
            str(k): int(v) for k, v in sub["detector_class"].value_counts().sort_index().items()
        }
        split_stats[split_name] = {
            "articles_count": n_art,
            "articles_pct": round(100.0 * n_art / total_articles, 4) if total_articles else 0.0,
            "product_codes_count": n_pcode,
            "product_codes_pct": round(100.0 * n_pcode / total_pcodes, 4) if total_pcodes else 0.0,
            "has_image_true_count": n_img,
            "missing_image_count": n_art - n_img,
            "detector_class_distribution": cls_counts,
        }

    elapsed_sec = round(time.perf_counter() - t_start, 3)
    summary = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "elapsed_sec": elapsed_sec,
        "input_silver_articles": silver_articles_path,
        "images_dir": str(images_dir),
        "output_parquet": str(out_parquet_path),
        "totals": {
            "articles_count": total_articles,
            "product_codes_count": total_pcodes,
            "has_image_true_count": total_with_images,
            "missing_image_count": total_articles - total_with_images,
        },
        "splits": split_stats,
    }

    out_report_path.parent.mkdir(parents=True, exist_ok=True)
    with out_report_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, allow_nan=False)

    print(
        f"[TASK-CV-01] Saved {total_articles} split rows ({total_with_images} with images) "
        f"to {out_parquet_path} & summary to {out_report_path} ({elapsed_sec:.2f}s)"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified Group Split of H&M catalog by product_code.")
    parser.add_argument("--smoke-test", action="store_true", help="Run on isolated smoke lakehouse.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    args = parser.parse_args()
    run_hm_catalog_split(smoke_test=args.smoke_test, seed=args.seed)


if __name__ == "__main__":
    main()
