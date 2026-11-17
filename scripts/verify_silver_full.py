"""Verify full Lakehouse Silver tables row counts, schemas, and partitions."""

from __future__ import annotations

import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session


def main() -> None:
    spark = build_spark_session("CheckFullSilver")
    print("=" * 60)
    print("VERIFYING FULL SILVER LAKEHOUSE TABLES")
    print("=" * 60)

    tables = ["articles", "customers", "customer_mapping"]
    for name in tables:
        df = spark.read.format("delta").load(f"data/lakehouse/silver/{name}")
        cnt = df.count()
        print(f"TABLE {name:18s}: {cnt:,} rows")
        if name == "customer_mapping":
            min_idx = df.selectExpr("min(customer_idx)").collect()[0][0]
            max_idx = df.selectExpr("max(customer_idx)").collect()[0][0]
            print(f"  -> customer_idx range: [{min_idx} .. {max_idx}]")

    df_tx = spark.read.format("delta").load("data/lakehouse/silver/transactions")
    total_tx = df_tx.count()
    w103_cnt = df_tx.filter("week_num = 103").count()
    w104_cnt = df_tx.filter("week_num = 104").count()
    min_week = df_tx.selectExpr("min(week_num)").collect()[0][0]
    max_week = df_tx.selectExpr("max(week_num)").collect()[0][0]

    print(f"TABLE transactions      : {total_tx:,} rows (week_num range: [{min_week} .. {max_week}])")
    print(f"  -> Dev Week 103       : {w103_cnt:,} rows")
    print(f"  -> Final Test Week 104: {w104_cnt:,} rows")
    print("=" * 60)

    # Check sample row for articles
    df_art = spark.read.format("delta").load("data/lakehouse/silver/articles")
    print("Sample Silver Article:")
    df_art.select("article_id", "product_code", "prod_name", "detector_class", "image_rel_path").show(2, truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()

