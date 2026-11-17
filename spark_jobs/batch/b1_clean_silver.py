"""Job B1: Clean Bronze tables into Delta Silver Layer (`customer_idx` int32 mapping & `week_num` partitioning).

Golden Rule #3 (AGENTS.md):
Map 64-character hex `customer_id` to `customer_idx` (int32) in Silver to save GBs of RAM during joins,
ALS, LightGBM, and Two-Tower training.
Golden Rule #4 (AGENTS.md):
Standard HM calendar anchored at 2018-09-19 gives Dev Week 103 and Final Test Week 104.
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
from src.utils.config import get_class_mapping_config, get_paths_config
from src.utils.id_utils import HM_WEEK_ANCHOR_DATE


def resolve_silver_io_paths(paths: dict[str, Any], smoke_test: bool = False) -> dict[str, str]:
    """Return isolated Bronze input and Silver output paths for smoke vs full runs."""
    if not smoke_test:
        return {
            "bronze_articles": str(paths["lakehouse"]["bronze"]["articles"]),
            "bronze_customers": str(paths["lakehouse"]["bronze"]["customers"]),
            "bronze_tx": str(paths["lakehouse"]["bronze"]["transactions"]),
            "silver_articles": str(paths["lakehouse"]["silver"]["articles"]),
            "silver_customers": str(paths["lakehouse"]["silver"]["customers"]),
            "silver_cust_map": str(paths["lakehouse"]["silver"]["customer_mapping"]),
            "silver_tx": str(paths["lakehouse"]["silver"]["transactions"]),
            "mapping_version": "v1_full",
        }

    smoke_base = str(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_tx = f"{smoke_base}/silver/transactions"
    prod_tx = str(paths["lakehouse"]["silver"]["transactions"])
    if Path(smoke_tx).resolve() == Path(prod_tx).resolve():
        raise ValueError("Safety violation (A03): smoke Silver path cannot equal production Silver path.")

    return {
        "bronze_articles": f"{smoke_base}/bronze/articles",
        "bronze_customers": f"{smoke_base}/bronze/customers",
        "bronze_tx": f"{smoke_base}/bronze/transactions",
        "silver_articles": f"{smoke_base}/silver/articles",
        "silver_customers": f"{smoke_base}/silver/customers",
        "silver_cust_map": f"{smoke_base}/silver/customer_mapping",
        "silver_tx": smoke_tx,
        "mapping_version": "v1_smoke",
    }


def clean_articles_to_silver(io_paths: dict[str, str], spark: Any = None) -> str:
    """Transform Bronze articles into Silver articles with detector_class and image_rel_path."""
    from pyspark.sql import functions as F

    if spark is None:
        spark = build_spark_session("B1_Clean_Articles")

    df_bronze = spark.read.format("delta").load(io_paths["bronze_articles"])

    # Build mapping from product_type_name -> detector_class from class_mapping.yaml
    mapping_cfg = get_class_mapping_config()
    detector_to_types = mapping_cfg.get("detector_to_hm_product_types", {})

    detector_expr = F.lit("other")
    for det_cls, type_list in detector_to_types.items():
        type_lower = [t.lower() for t in type_list]
        detector_expr = F.when(F.lower(F.col("product_type_name")).isin(type_lower), det_cls).otherwise(
            detector_expr
        )

    df_silver = df_bronze.select(
        F.col("article_id"),
        F.substring(F.col("article_id"), 1, 7).alias("product_code"),
        F.coalesce(F.col("prod_name"), F.lit("")).alias("prod_name"),
        F.col("product_type_no").cast("int"),
        F.coalesce(F.col("product_type_name"), F.lit("Unknown")).alias("product_type_name"),
        F.coalesce(F.col("product_group_name"), F.lit("Unknown")).alias("product_group_name"),
        F.col("graphical_appearance_no").cast("int"),
        F.coalesce(F.col("graphical_appearance_name"), F.lit("Unknown")).alias("graphical_appearance_name"),
        F.col("colour_group_code").cast("int"),
        F.coalesce(F.col("colour_group_name"), F.lit("Unknown")).alias("colour_group_name"),
        F.coalesce(F.col("perceived_colour_value_name"), F.lit("Unknown")).alias(
            "perceived_colour_value_name"
        ),
        F.col("index_group_no").cast("int"),
        F.coalesce(F.col("index_group_name"), F.lit("Unknown")).alias("index_group_name"),
        F.col("section_no").cast("int"),
        F.col("garment_group_no").cast("int"),
        F.coalesce(F.col("garment_group_name"), F.lit("Unknown")).alias("garment_group_name"),
        F.coalesce(F.col("detail_desc"), F.lit("")).alias("detail_desc"),
        detector_expr.alias("detector_class"),
        F.concat(F.substring(F.col("article_id"), 1, 3), F.lit("/"), F.col("article_id"), F.lit(".jpg")).alias(
            "image_rel_path"
        ),
    )

    df_silver.write.format("delta").mode("overwrite").save(io_paths["silver_articles"])
    return io_paths["silver_articles"]


def clean_customers_and_mapping_to_silver(
    io_paths: dict[str, str], spark: Any = None
) -> tuple[str, str]:
    """Transform Bronze customers into Silver customers and customer_mapping."""
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    if spark is None:
        spark = build_spark_session("B1_Clean_Customers")

    cust_bronze = spark.read.format("delta").load(io_paths["bronze_customers"])

    # 1. Generate dense customer_idx int32 (0 .. N-1)
    w = Window.orderBy("customer_id")
    cust_map = (
        cust_bronze.select("customer_id")
        .distinct()
        .withColumn("customer_idx", (F.row_number().over(w) - 1).cast("int"))
        .withColumn("mapping_version", F.lit(io_paths["mapping_version"]))
    )
    cust_map.write.format("delta").mode("overwrite").save(io_paths["silver_cust_map"])

    # 2. Enrich customers table
    age_is_null_expr = (
        F.when(F.col("age").isNull() | (F.trim(F.col("age")) == ""), 1).otherwise(0).cast("byte")
    )
    imputed_age = F.coalesce(F.col("age").cast("float").cast("smallint"), F.lit(32).cast("smallint"))

    age_bucket_expr = (
        F.when(imputed_age <= 22, "16-22")
        .when(imputed_age <= 30, "23-30")
        .when(imputed_age <= 45, "31-45")
        .otherwise("46+")
    )

    status_clean = F.upper(F.trim(F.col("club_member_status")))
    club_status_expr = (
        F.when(status_clean.isin(["ACTIVE", "PRE-CREATE", "LEFT CLUB"]), status_clean).otherwise("UNKNOWN")
    )

    freq_clean = F.trim(F.col("fashion_news_frequency"))
    fashion_freq_expr = (
        F.when(freq_clean.isin(["Regularly", "Monthly"]), freq_clean).otherwise("NONE")
    )

    active_expr = F.when(F.col("Active").cast("float") == 1.0, 1).otherwise(0).cast("byte")

    cust_silver = (
        cust_bronze.join(cust_map.select("customer_id", "customer_idx"), on="customer_id", how="inner")
        .withColumn("mapping_version", F.lit(io_paths["mapping_version"]))
        .withColumn("age_is_null", age_is_null_expr)
        .withColumn("age", imputed_age)
        .withColumn("age_bucket", age_bucket_expr)
        .withColumn("club_member_status", club_status_expr)
        .withColumn("fashion_news_frequency", fashion_freq_expr)
        .withColumn("active_flag", active_expr)
        .select(
            "customer_idx",
            "customer_id",
            "mapping_version",
            "age",
            "age_is_null",
            "age_bucket",
            "club_member_status",
            "fashion_news_frequency",
            "active_flag",
        )
    )

    cust_silver.write.format("delta").mode("overwrite").save(io_paths["silver_customers"])
    return io_paths["silver_cust_map"], io_paths["silver_customers"]


def clean_transactions_to_silver(io_paths: dict[str, str], spark: Any = None) -> str:
    """Transform Bronze transactions into Silver transactions partitioned by week_num."""
    from pyspark.sql import functions as F

    if spark is None:
        spark = build_spark_session("B1_Clean_Transactions")

    tx_bronze = spark.read.format("delta").load(io_paths["bronze_tx"])
    cust_map = spark.read.format("delta").load(io_paths["silver_cust_map"])

    # Compute canonical week_num anchored at 2018-09-19 so that:
    # - Dev Week (2020-09-09 .. 2020-09-15) is week_num = 103
    # - Final Test Week (2020-09-16 .. 2020-09-22) is week_num = 104
    anchor_date = F.lit(HM_WEEK_ANCHOR_DATE.isoformat()).cast("date")
    tx_silver = (
        tx_bronze.join(cust_map.select("customer_id", "customer_idx"), on="customer_id", how="inner")
        .withColumn("week_num", F.floor(F.datediff(F.col("t_dat"), anchor_date) / 7).cast("smallint"))
        .select(
            "t_dat",
            "week_num",
            "customer_idx",
            "article_id",
            F.col("price").cast("float"),
            F.col("sales_channel_id").cast("byte"),
        )
    )

    tx_silver.write.format("delta").partitionBy("week_num").mode("overwrite").save(
        io_paths["silver_tx"]
    )
    return io_paths["silver_tx"]


def build_silver_tables(smoke_test: bool = False, spark: Any = None) -> dict[str, str]:
    """Transform Bronze tables into cleaned, indexed, week-partitioned Silver Delta tables."""
    paths = get_paths_config()
    io_paths = resolve_silver_io_paths(paths, smoke_test=smoke_test)
    if spark is None:
        spark = build_spark_session("B1_Clean_Silver")

    clean_articles_to_silver(io_paths, spark=spark)
    clean_customers_and_mapping_to_silver(io_paths, spark=spark)
    clean_transactions_to_silver(io_paths, spark=spark)

    return io_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean Bronze tables into Silver Delta Lake.")
    parser.add_argument("--smoke-test", action="store_true", help="Run on isolated smoke lakehouse.")
    args = parser.parse_args()
    build_silver_tables(smoke_test=args.smoke_test)
