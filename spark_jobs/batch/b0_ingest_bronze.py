"""Job B0: Ingest raw H&M CSVs into Delta Bronze Layer with explicit schema and 10-char article_id padding.

Golden Rule #2 (AGENTS.md):
Never use `inferSchema=True` on H&M CSVs because `article_id` ('0108775015') will lose its leading zero.
Golden Rule #6 (AGENTS.md):
Smoke runs must be isolated to data/lakehouse_smoke/ and never overwrite production tables.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session
from src.utils.config import get_paths_config


def resolve_bronze_output_path(
    paths: dict[str, Any],
    table_key: str = "transactions",
    smoke_test: bool = False,
    limit_rows: int | None = None,
    output_override: str | None = None,
) -> str:
    """Resolve Bronze output directory and prevent smoke runs from overwriting production Bronze tables."""
    prod_path = str(paths["lakehouse"]["bronze"][table_key])
    is_partial = smoke_test or (limit_rows is not None)

    if output_override:
        target = str(output_override)
    elif is_partial:
        smoke_base = str(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
        target = f"{smoke_base}/bronze/{table_key}"
    else:
        target = prod_path

    if is_partial and Path(target).resolve() == Path(prod_path).resolve():
        raise ValueError(
            f"Safety violation (A03): Refusing to overwrite production Bronze path '{prod_path}' "
            "during a smoke/limited run. Use smoke_base_dir or an explicit isolated output path."
        )
    return target


def ingest_articles_to_bronze(
    limit_rows: int | None = None,
    smoke_test: bool = False,
    output_override: str | None = None,
    spark: Any = None,
) -> str:
    """Read raw articles.csv with explicit StringType for all columns and write to Delta Bronze."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import StringType, StructField, StructType

    paths = get_paths_config()
    target_path = resolve_bronze_output_path(
        paths=paths,
        table_key="articles",
        smoke_test=smoke_test,
        limit_rows=limit_rows,
        output_override=output_override,
    )
    if spark is None:
        spark = build_spark_session("B0_Ingest_Articles")

    articles_schema = StructType(
        [
            StructField("article_id", StringType(), False),
            StructField("product_code", StringType(), False),
            StructField("prod_name", StringType(), True),
            StructField("product_type_no", StringType(), True),
            StructField("product_type_name", StringType(), True),
            StructField("product_group_name", StringType(), True),
            StructField("graphical_appearance_no", StringType(), True),
            StructField("graphical_appearance_name", StringType(), True),
            StructField("colour_group_code", StringType(), True),
            StructField("colour_group_name", StringType(), True),
            StructField("perceived_colour_value_id", StringType(), True),
            StructField("perceived_colour_value_name", StringType(), True),
            StructField("perceived_colour_master_id", StringType(), True),
            StructField("perceived_colour_master_name", StringType(), True),
            StructField("department_no", StringType(), True),
            StructField("department_name", StringType(), True),
            StructField("index_code", StringType(), True),
            StructField("index_name", StringType(), True),
            StructField("index_group_no", StringType(), True),
            StructField("index_group_name", StringType(), True),
            StructField("section_no", StringType(), True),
            StructField("section_name", StringType(), True),
            StructField("garment_group_no", StringType(), True),
            StructField("garment_group_name", StringType(), True),
            StructField("detail_desc", StringType(), True),
        ]
    )

    df = spark.read.csv(paths["raw"]["articles_csv"], header=True, schema=articles_schema)
    if limit_rows is not None:
        df = df.limit(limit_rows)

    trimmed_id = F.trim(F.col("article_id"))
    df_valid = df.filter(
        F.col("article_id").isNotNull()
        & trimmed_id.rlike("^[0-9]{1,10}$")
        & (trimmed_id.cast("bigint") > 0)
    )

    df_clean = df_valid.withColumn("article_id", F.lpad(trimmed_id, 10, "0")).withColumn(
        "product_code", F.substring(F.lpad(trimmed_id, 10, "0"), 1, 7)
    )

    df_clean.write.format("delta").mode("overwrite").save(target_path)
    return target_path


def ingest_customers_to_bronze(
    limit_rows: int | None = None,
    smoke_test: bool = False,
    output_override: str | None = None,
    spark: Any = None,
) -> str:
    """Read raw customers.csv with explicit StringType for all columns and write to Delta Bronze."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import StringType, StructField, StructType

    paths = get_paths_config()
    target_path = resolve_bronze_output_path(
        paths=paths,
        table_key="customers",
        smoke_test=smoke_test,
        limit_rows=limit_rows,
        output_override=output_override,
    )
    if spark is None:
        spark = build_spark_session("B0_Ingest_Customers")

    customers_schema = StructType(
        [
            StructField("customer_id", StringType(), False),
            StructField("FN", StringType(), True),
            StructField("Active", StringType(), True),
            StructField("club_member_status", StringType(), True),
            StructField("fashion_news_frequency", StringType(), True),
            StructField("age", StringType(), True),
            StructField("postal_code", StringType(), True),
        ]
    )

    df = spark.read.csv(paths["raw"]["customers_csv"], header=True, schema=customers_schema)
    if limit_rows is not None:
        df = df.limit(limit_rows)

    trimmed_cust = F.trim(F.col("customer_id"))
    df_valid = df.filter(trimmed_cust.isNotNull() & (F.length(trimmed_cust) == 64))
    df_clean = df_valid.withColumn("customer_id", trimmed_cust)

    df_clean.write.format("delta").mode("overwrite").save(target_path)
    return target_path


def ingest_transactions_to_bronze(
    limit_rows: int | None = None,
    smoke_test: bool = False,
    output_override: str | None = None,
    spark: Any = None,
) -> str:
    """Read raw transactions_train.csv with explicit StringType for article_id and write to Delta Bronze."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import FloatType, IntegerType, StringType, StructField, StructType

    paths = get_paths_config()
    target_path = resolve_bronze_output_path(
        paths=paths,
        table_key="transactions",
        smoke_test=smoke_test,
        limit_rows=limit_rows,
        output_override=output_override,
    )
    if spark is None:
        spark = build_spark_session("B0_Ingest_Transactions")

    tx_schema = StructType(
        [
            StructField("t_dat", StringType(), nullable=False),
            StructField("customer_id", StringType(), nullable=False),
            StructField("article_id", StringType(), nullable=False),
            StructField("price", FloatType(), nullable=True),
            StructField("sales_channel_id", IntegerType(), nullable=True),
        ]
    )

    df = spark.read.csv(paths["raw"]["transactions_csv"], header=True, schema=tx_schema)
    if limit_rows is not None:
        df = df.limit(limit_rows)

    trimmed_id = F.trim(F.col("article_id"))
    df_valid = df.filter(
        F.col("article_id").isNotNull()
        & trimmed_id.rlike("^[0-9]{1,10}$")
        & (trimmed_id.cast("bigint") > 0)
        & F.col("customer_id").isNotNull()
        & (F.length(F.trim(F.col("customer_id"))) == 64)
    )

    df_clean = df_valid.withColumn("article_id", F.lpad(trimmed_id, 10, "0")).withColumn(
        "t_dat", F.to_date(F.col("t_dat"), "yyyy-MM-dd")
    )

    df_clean.write.format("delta").mode("overwrite").save(target_path)
    return target_path


def ingest_all_bronze(
    limit_rows: int | None = None,
    smoke_test: bool = False,
    spark: Any = None,
) -> dict[str, str]:
    """Ingest articles, customers, and transactions into Bronze Delta Lake."""
    if spark is None:
        spark = build_spark_session("B0_Ingest_All_Bronze")

    articles_path = ingest_articles_to_bronze(
        limit_rows=limit_rows, smoke_test=smoke_test, spark=spark
    )
    customers_path = ingest_customers_to_bronze(
        limit_rows=limit_rows, smoke_test=smoke_test, spark=spark
    )
    tx_path = ingest_transactions_to_bronze(
        limit_rows=limit_rows, smoke_test=smoke_test, spark=spark
    )

    return {
        "articles": articles_path,
        "customers": customers_path,
        "transactions": tx_path,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest H&M raw CSVs into Delta Bronze.")
    parser.add_argument(
        "--smoke-test", action="store_true", help="Run on 5,000 rows into isolated smoke lakehouse."
    )
    parser.add_argument(
        "--table",
        choices=["all", "articles", "customers", "transactions"],
        default="all",
        help="Specify which table to ingest (default: all).",
    )
    parser.add_argument("--output", type=str, default=None, help="Optional explicit output path.")
    args = parser.parse_args()

    limit = 5000 if args.smoke_test else None
    if args.table == "articles":
        ingest_articles_to_bronze(limit_rows=limit, smoke_test=args.smoke_test, output_override=args.output)
    elif args.table == "customers":
        ingest_customers_to_bronze(limit_rows=limit, smoke_test=args.smoke_test, output_override=args.output)
    elif args.table == "transactions":
        ingest_transactions_to_bronze(limit_rows=limit, smoke_test=args.smoke_test, output_override=args.output)
    else:
        ingest_all_bronze(limit_rows=limit, smoke_test=args.smoke_test)
