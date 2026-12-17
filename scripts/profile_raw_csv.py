"""Profile raw H&M CSV datasets BEFORE Bronze/Silver cleansing (Data Quality Audit).

Reads `articles.csv`, `customers.csv`, and `transactions_train.csv` with explicit
StringType schemas (Golden Rule #2: NEVER use `inferSchema=True`) to detect:
- Missing values (NULL / empty string) per column
- Leading-zero `article_id` values and malformed IDs
- Malformed 64-char hex `customer_id` values & estimated string memory footprint
- Age missingness/outliers and inconsistent categorical casing (`None` vs `NONE`)
- Invalid `price <= 0`, invalid `t_dat`, invalid `sales_channel_id`
- Duplicate primary keys and orphan foreign keys (referential integrity)
- Missing catalog images on disk (if `data/raw/hm/images` exists)

Usage:
    # Fast smoke check on first 50,000 rows per table:
    .\\.venv\\Scripts\\python.exe scripts\\profile_raw_csv.py --smoke-test

    # Full audit on all 31.79M rows:
    .\\.venv\\Scripts\\python.exe scripts\\profile_raw_csv.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session
from src.utils.config import get_paths_config


def _null_or_blank_counts(df: Any) -> dict[str, int]:
    """Count NULL or whitespace-only string values for every column in a single Spark pass."""
    from pyspark.sql import functions as F

    exprs = [
        F.sum(
            F.when(F.col(c).isNull() | (F.trim(F.col(c)) == ""), F.lit(1)).otherwise(F.lit(0))
        ).alias(c)
        for c in df.columns
    ]
    row = df.agg(*exprs).collect()[0].asDict()
    return {col: int(row[col] or 0) for col in df.columns}


def _read_csv_all_string(spark: Any, path: str, limit_rows: int | None = None) -> Any:
    """Read CSV with all columns forced to StringType (no inferSchema)."""
    # Read header first to build an explicit all-StringType schema
    header_df = spark.read.option("header", "true").option("inferSchema", "false").csv(path)
    df = header_df
    if limit_rows is not None:
        df = df.limit(int(limit_rows))
    return df


def profile_articles(spark: Any, csv_path: str, images_dir: str, limit_rows: int | None) -> dict[str, Any]:
    from pyspark.sql import functions as F

    df = _read_csv_all_string(spark, csv_path, limit_rows=limit_rows).cache()
    total_rows = int(df.count())
    null_counts = _null_or_blank_counts(df)

    stats = df.agg(
        F.countDistinct("article_id").alias("unique_article_id"),
        F.sum(F.when(F.col("article_id").startswith("0"), 1).otherwise(0)).alias("leading_zero_ids"),
        F.sum(F.when(F.length("article_id") != 10, 1).otherwise(0)).alias("len_not_10_ids"),
        F.sum(F.when(~F.col("article_id").rlike("^[0-9]{1,10}$"), 1).otherwise(0)).alias("invalid_format_ids"),
    ).collect()[0]

    # Check missing images on disk (only when not limited or on sampled IDs)
    missing_images_count: int | None = None
    img_root = Path(images_dir)
    if img_root.exists():
        article_ids = [r["article_id"] for r in df.select("article_id").distinct().collect() if r["article_id"]]
        missing = 0
        for aid in article_ids:
            padded = aid.zfill(10)
            if not (img_root / padded[:3] / f"{padded}.jpg").exists():
                missing += 1
        missing_images_count = missing

    df.unpersist()

    non_zero_nulls = {k: v for k, v in null_counts.items() if v > 0}
    return {
        "file_path": csv_path,
        "total_rows": total_rows,
        "unique_article_id": int(stats["unique_article_id"] or 0),
        "duplicate_article_id_rows": total_rows - int(stats["unique_article_id"] or 0),
        "leading_zero_article_id_count": int(stats["leading_zero_ids"] or 0),
        "article_id_len_not_10_count": int(stats["len_not_10_ids"] or 0),
        "article_id_invalid_format_count": int(stats["invalid_format_ids"] or 0),
        "missing_images_on_disk": missing_images_count,
        "columns_with_null_or_blank": non_zero_nulls,
        "all_column_null_or_blank_counts": null_counts,
    }


def profile_customers(spark: Any, csv_path: str, limit_rows: int | None) -> dict[str, Any]:
    from pyspark.sql import functions as F

    df = _read_csv_all_string(spark, csv_path, limit_rows=limit_rows).cache()
    total_rows = int(df.count())
    null_counts = _null_or_blank_counts(df)

    age_num = F.col("age").cast("double")
    stats = df.agg(
        F.countDistinct("customer_id").alias("unique_customer_id"),
        F.sum(F.when(~F.col("customer_id").rlike("^[0-9a-fA-F]{64}$"), 1).otherwise(0)).alias("invalid_hex64_ids"),
        F.min(age_num).alias("min_age"),
        F.max(age_num).alias("max_age"),
        F.sum(F.when(age_num.isNotNull() & ((age_num < 13) | (age_num > 100)), 1).otherwise(0)).alias("age_outliers"),
        F.sum(
            F.when(F.col("age").isNotNull() & (F.trim(F.col("age")) != "") & age_num.isNull(), 1).otherwise(0)
        ).alias("age_non_numeric"),
    ).collect()[0]

    news_dist = [
        {"value": r["fashion_news_frequency"], "count": int(r["cnt"])}
        for r in df.groupBy("fashion_news_frequency").count().withColumnRenamed("count", "cnt").orderBy(F.desc("cnt")).collect()
    ]
    club_dist = [
        {"value": r["club_member_status"], "count": int(r["cnt"])}
        for r in df.groupBy("club_member_status").count().withColumnRenamed("count", "cnt").orderBy(F.desc("cnt")).collect()
    ]

    df.unpersist()

    non_zero_nulls = {k: v for k, v in null_counts.items() if v > 0}
    return {
        "file_path": csv_path,
        "total_rows": total_rows,
        "unique_customer_id": int(stats["unique_customer_id"] or 0),
        "duplicate_customer_id_rows": total_rows - int(stats["unique_customer_id"] or 0),
        "invalid_customer_id_hex64_count": int(stats["invalid_hex64_ids"] or 0),
        "age_min": float(stats["min_age"]) if stats["min_age"] is not None else None,
        "age_max": float(stats["max_age"]) if stats["max_age"] is not None else None,
        "age_outlier_lt13_or_gt100_count": int(stats["age_outliers"] or 0),
        "age_non_numeric_count": int(stats["age_non_numeric"] or 0),
        "fashion_news_frequency_values": news_dist,
        "club_member_status_values": club_dist,
        "columns_with_null_or_blank": non_zero_nulls,
        "all_column_null_or_blank_counts": null_counts,
    }


def profile_transactions(
    spark: Any,
    tx_path: str,
    articles_path: str,
    customers_path: str,
    limit_rows: int | None,
) -> dict[str, Any]:
    from pyspark.sql import functions as F

    df = _read_csv_all_string(spark, tx_path, limit_rows=limit_rows)
    total_rows = int(df.count())
    null_counts = _null_or_blank_counts(df)

    price_num = F.col("price").cast("double")
    t_date = F.to_date(F.col("t_dat"), "yyyy-MM-dd")

    stats = df.agg(
        F.min(t_date).alias("min_t_dat"),
        F.max(t_date).alias("max_t_dat"),
        F.sum(F.when(t_date.isNull(), 1).otherwise(0)).alias("invalid_date_rows"),
        F.sum(F.when(price_num.isNull() | (price_num <= 0.0), 1).otherwise(0)).alias("invalid_or_nonpositive_price"),
        F.min(price_num).alias("min_price"),
        F.max(price_num).alias("max_price"),
        F.sum(F.when(~F.col("sales_channel_id").isin("1", "2"), 1).otherwise(0)).alias("invalid_channel_rows"),
        F.sum(F.when(~F.col("article_id").rlike("^[0-9]{1,10}$"), 1).otherwise(0)).alias("invalid_article_id_rows"),
        F.sum(F.when(F.col("article_id").startswith("0"), 1).otherwise(0)).alias("leading_zero_article_id_rows"),
        F.sum(F.when(~F.col("customer_id").rlike("^[0-9a-fA-F]{64}$"), 1).otherwise(0)).alias("invalid_customer_id_rows"),
    ).collect()[0]

    # Referential integrity check (only meaningful when full catalog/customers are loaded)
    df_art_ids = _read_csv_all_string(spark, articles_path).select(
        F.lpad(F.col("article_id"), 10, "0").alias("article_id")
    ).distinct()
    df_cust_ids = _read_csv_all_string(spark, customers_path).select("customer_id").distinct()

    df_tx_norm = df.select(
        F.lpad(F.col("article_id"), 10, "0").alias("article_id"),
        F.col("customer_id"),
    )
    orphan_articles = int(df_tx_norm.join(F.broadcast(df_art_ids), on="article_id", how="left_anti").count())
    orphan_customers = int(df_tx_norm.join(df_cust_ids, on="customer_id", how="left_anti").count())

    # Estimate raw 64-byte string customer_id footprint vs int32 (4-byte)
    raw_cid_mb = round((total_rows * 64) / (1024 * 1024), 2)
    int32_cid_mb = round((total_rows * 4) / (1024 * 1024), 2)

    non_zero_nulls = {k: v for k, v in null_counts.items() if v > 0}
    return {
        "file_path": tx_path,
        "total_rows": total_rows,
        "min_t_dat": str(stats["min_t_dat"]) if stats["min_t_dat"] is not None else None,
        "max_t_dat": str(stats["max_t_dat"]) if stats["max_t_dat"] is not None else None,
        "invalid_date_rows": int(stats["invalid_date_rows"] or 0),
        "invalid_or_nonpositive_price_rows": int(stats["invalid_or_nonpositive_price"] or 0),
        "min_price": float(stats["min_price"]) if stats["min_price"] is not None else None,
        "max_price": float(stats["max_price"]) if stats["max_price"] is not None else None,
        "invalid_sales_channel_rows": int(stats["invalid_channel_rows"] or 0),
        "invalid_article_id_rows": int(stats["invalid_article_id_rows"] or 0),
        "leading_zero_article_id_rows": int(stats["leading_zero_article_id_rows"] or 0),
        "invalid_customer_id_hex64_rows": int(stats["invalid_customer_id_rows"] or 0),
        "orphan_article_id_rows": orphan_articles,
        "orphan_customer_id_rows": orphan_customers,
        "customer_id_raw_64b_mb": raw_cid_mb,
        "customer_idx_int32_4b_mb": int32_cid_mb,
        "columns_with_null_or_blank": non_zero_nulls,
        "all_column_null_or_blank_counts": null_counts,
    }


def _print_summary(report: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print(f"RAW H&M CSV DATA QUALITY PROFILE (mode={report['mode']})")
    print("=" * 72)

    art = report["articles"]
    print(f"\n[1] articles.csv ({art['total_rows']:,} rows)")
    print(f"    - Duplicate article_id      : {art['duplicate_article_id_rows']:,}")
    print(f"    - Leading-zero article_id   : {art['leading_zero_article_id_count']:,} (se mat so 0 neu inferSchema=True!)")
    print(f"    - Invalid format / len!=10  : {art['article_id_invalid_format_count']:,} / {art['article_id_len_not_10_count']:,}")
    print(f"    - Missing images on disk    : {art['missing_images_on_disk']}")
    print(f"    - Columns with NULL/blank   : {art['columns_with_null_or_blank']}")

    cust = report["customers"]
    print(f"\n[2] customers.csv ({cust['total_rows']:,} rows)")
    print(f"    - Duplicate customer_id     : {cust['duplicate_customer_id_rows']:,}")
    print(f"    - Invalid 64-hex IDs        : {cust['invalid_customer_id_hex64_count']:,}")
    print(f"    - Age min / max / outliers  : {cust['age_min']} / {cust['age_max']} / {cust['age_outlier_lt13_or_gt100_count']:,}")
    print(f"    - fashion_news_frequency    : {cust['fashion_news_frequency_values']}")
    print(f"    - Columns with NULL/blank   : {cust['columns_with_null_or_blank']}")

    tx = report["transactions"]
    print(f"\n[3] transactions_train.csv ({tx['total_rows']:,} rows)")
    print(f"    - Date range                : {tx['min_t_dat']} -> {tx['max_t_dat']} (invalid={tx['invalid_date_rows']:,})")
    print(f"    - Price min / max / <=0     : {tx['min_price']} / {tx['max_price']} / {tx['invalid_or_nonpositive_price_rows']:,}")
    print(f"    - Leading-zero article_id   : {tx['leading_zero_article_id_rows']:,}")
    print(f"    - Invalid channel (!=1,2)   : {tx['invalid_sales_channel_rows']:,}")
    print(f"    - Orphan article / customer : {tx['orphan_article_id_rows']:,} / {tx['orphan_customer_id_rows']:,}")
    print(
        f"    - customer_id footprint     : {tx['customer_id_raw_64b_mb']} MB (64-char hex) "
        f"-> {tx['customer_idx_int32_4b_mb']} MB (int32, giam 16x)"
    )
    print(f"    - Columns with NULL/blank   : {tx['columns_with_null_or_blank']}")
    print("=" * 72 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile raw H&M CSV quality before Bronze/Silver cleansing.")
    parser.add_argument("--smoke-test", action="store_true", help="Scan only first 50,000 rows per table.")
    parser.add_argument("--limit", type=int, default=None, help="Optional custom row limit per table.")
    parser.add_argument("--driver-memory", type=str, default="4g", help="Spark driver memory (default: 4g).")
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional output JSON path (defaults to reports/tables/raw_data_quality_profile.json in full mode).",
    )
    args = parser.parse_args()

    limit_rows = args.limit if args.limit is not None else (50_000 if args.smoke_test else None)
    mode = "smoke" if limit_rows is not None else "full"

    paths = get_paths_config()
    raw_cfg = paths["raw"]
    articles_csv = str(raw_cfg["articles_csv"])
    customers_csv = str(raw_cfg["customers_csv"])
    tx_csv = str(raw_cfg["transactions_csv"])
    images_dir = str(raw_cfg["images_dir"])

    if args.output_json:
        out_path = Path(args.output_json)
    elif mode == "smoke":
        smoke_base = str(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
        out_path = Path(smoke_base) / "raw_data_quality_profile_smoke.json"
    else:
        out_path = Path("reports/tables/raw_data_quality_profile.json")

    t0 = time.perf_counter()
    spark = build_spark_session("Profile_Raw_HM_CSV", driver_memory=args.driver_memory)
    try:
        report: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "limit_rows": limit_rows,
            "articles": profile_articles(spark, articles_csv, images_dir, limit_rows=limit_rows),
            "customers": profile_customers(spark, customers_csv, limit_rows=limit_rows),
            "transactions": profile_transactions(spark, tx_csv, articles_csv, customers_csv, limit_rows=limit_rows),
        }
        report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    finally:
        spark.stop()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_summary(report)
    print(f"Saved JSON report to: {out_path}")


if __name__ == "__main__":
    main()
