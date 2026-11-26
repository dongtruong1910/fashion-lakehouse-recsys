"""Job B3: Time-Decayed Popularity Gold Tables (`popularity_global` & `popularity_age`).

Enforces strict temporal zero-leakage (Golden Rule #4):
For each `target_week`, only transactions strictly before `week_start(target_week)`
within the lookback window (`lookback_days = 28` by default) are used, verified via
`validate_no_temporal_leakage(max_t_dat, target_week)`.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path
import sys
from typing import Any

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session
from src.utils.config import get_model_config, get_paths_config
from src.utils.id_utils import hm_week_num_to_date_range, validate_no_temporal_leakage


def resolve_popularity_io_paths(
    paths: dict[str, Any], smoke_test: bool = False
) -> dict[str, str]:
    """Resolve isolated Silver input and Gold output paths for smoke vs full runs."""
    prod_global = str(paths["lakehouse"]["gold"]["popularity_global"])
    prod_age = str(paths["lakehouse"]["gold"]["popularity_age"])

    if not smoke_test:
        return {
            "silver_transactions": str(paths["lakehouse"]["silver"]["transactions"]),
            "silver_customers": str(paths["lakehouse"]["silver"]["customers"]),
            "gold_popularity_global": prod_global,
            "gold_popularity_age": prod_age,
        }

    smoke_base = str(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_global = f"{smoke_base}/gold/popularity_global"
    smoke_age = f"{smoke_base}/gold/popularity_age"
    if Path(smoke_global).resolve() == Path(prod_global).resolve():
        raise ValueError("Safety violation (A03): smoke Gold path cannot equal production Gold path.")
    return {
        "silver_transactions": f"{smoke_base}/silver/transactions",
        "silver_customers": f"{smoke_base}/silver/customers",
        "gold_popularity_global": smoke_global,
        "gold_popularity_age": smoke_age,
    }


def compute_popularity_frames_for_week(
    df_tx: Any,
    df_customers: Any,
    target_week: int,
    decay_lambda: float = 0.08,
    lookback_days: int = 28,
    top_k: int = 200,
) -> tuple[Any, Any, str | None]:
    """Compute `(popularity_global_df, popularity_age_df, max_feature_date)` for one `target_week`."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, IntegerType, LongType, ShortType, StringType, StructField, StructType
    from pyspark.sql.window import Window

    week_start, _ = hm_week_num_to_date_range(target_week)
    cutoff_date = week_start - timedelta(days=1)
    min_date = cutoff_date - timedelta(days=lookback_days - 1)

    df_hist = df_tx.filter(
        (F.col("week_num") < target_week)
        & (F.col("t_dat") >= F.lit(min_date.isoformat()).cast("date"))
        & (F.col("t_dat") <= F.lit(cutoff_date.isoformat()).cast("date"))
    )

    max_row = df_hist.agg(F.max("t_dat").alias("max_t_dat")).collect()[0]
    max_t_dat = max_row["max_t_dat"]

    spark = df_tx.sparkSession

    if max_t_dat is None:
        empty_global = spark.range(0).select(
            F.lit("").cast("string").alias("article_id"),
            F.lit(0.0).cast("double").alias("pop_score"),
            F.lit(0).cast("long").alias("purchase_count"),
            F.lit(0).cast("int").alias("rank"),
            F.lit(target_week).cast("smallint").alias("target_week"),
        )
        empty_age = spark.range(0).select(
            F.lit("").cast("string").alias("age_bucket"),
            F.lit("").cast("string").alias("article_id"),
            F.lit(0.0).cast("double").alias("pop_score"),
            F.lit(0).cast("long").alias("purchase_count"),
            F.lit(0).cast("int").alias("rank"),
            F.lit(target_week).cast("smallint").alias("target_week"),
        )
        return empty_global, empty_age, None

    validate_no_temporal_leakage(max_t_dat, target_week)
    max_date_str = str(max_t_dat)

    cutoff_lit = F.lit(cutoff_date.isoformat()).cast("date")
    df_weighted = df_hist.withColumn(
        "delta_days", F.datediff(cutoff_lit, F.col("t_dat")).cast("double")
    ).withColumn(
        "decay_weight", F.exp(-F.lit(float(decay_lambda)) * F.col("delta_days"))
    )

    w_global = Window.orderBy(
        F.col("pop_score").desc(), F.col("purchase_count").desc(), F.col("article_id").asc()
    )
    pop_global = (
        df_weighted.groupBy("article_id")
        .agg(
            F.sum("decay_weight").alias("pop_score"),
            F.count(F.lit(1)).cast("long").alias("purchase_count"),
        )
        .withColumn("rank", F.row_number().over(w_global).cast("int"))
        .filter(F.col("rank") <= top_k)
        .withColumn("target_week", F.lit(target_week).cast("smallint"))
        .select("article_id", "pop_score", "purchase_count", "rank", "target_week")
    )

    w_age = Window.partitionBy("age_bucket").orderBy(
        F.col("pop_score").desc(), F.col("purchase_count").desc(), F.col("article_id").asc()
    )
    pop_age = (
        df_weighted.join(df_customers.select("customer_idx", "age_bucket"), on="customer_idx", how="inner")
        .groupBy("age_bucket", "article_id")
        .agg(
            F.sum("decay_weight").alias("pop_score"),
            F.count(F.lit(1)).cast("long").alias("purchase_count"),
        )
        .withColumn("rank", F.row_number().over(w_age).cast("int"))
        .filter(F.col("rank") <= top_k)
        .withColumn("target_week", F.lit(target_week).cast("smallint"))
        .select("age_bucket", "article_id", "pop_score", "purchase_count", "rank", "target_week")
    )

    return pop_global, pop_age, max_date_str


def build_popularity_tables(
    target_weeks: list[int] | None = None,
    lookback_days: int = 28,
    top_k: int = 200,
    smoke_test: bool = False,
    spark: Any = None,
) -> dict[str, Any]:
    """Compute and write `gold/popularity_global` and `gold/popularity_age` Delta tables."""
    weeks = target_weeks or [103, 104]
    paths = get_paths_config()
    model_cfg = get_model_config()
    decay_lambda = float(model_cfg["recsys"]["popularity_decay_lambda"])
    io_paths = resolve_popularity_io_paths(paths, smoke_test=smoke_test)

    own_spark = spark is None
    if own_spark:
        spark = build_spark_session("B3_Popularity_Gold")

    try:
        df_tx = spark.read.format("delta").load(io_paths["silver_transactions"])
        df_cust = spark.read.format("delta").load(io_paths["silver_customers"]).cache()

        global_frames = []
        age_frames = []
        verified_cutoffs: dict[int, str | None] = {}

        for w in weeks:
            g_df, a_df, max_dt = compute_popularity_frames_for_week(
                df_tx=df_tx,
                df_customers=df_cust,
                target_week=w,
                decay_lambda=decay_lambda,
                lookback_days=lookback_days,
                top_k=top_k,
            )
            verified_cutoffs[w] = max_dt
            global_frames.append(g_df)
            age_frames.append(a_df)

        all_global = global_frames[0]
        for f in global_frames[1:]:
            all_global = all_global.unionByName(f)

        all_age = age_frames[0]
        for f in age_frames[1:]:
            all_age = all_age.unionByName(f)

        all_global.write.format("delta").partitionBy("target_week").mode("overwrite").option(
            "overwriteSchema", "true"
        ).save(io_paths["gold_popularity_global"])

        all_age.write.format("delta").partitionBy("target_week").mode("overwrite").option(
            "overwriteSchema", "true"
        ).save(io_paths["gold_popularity_age"])

        g_cnt = int(spark.read.format("delta").load(io_paths["gold_popularity_global"]).count())
        a_cnt = int(spark.read.format("delta").load(io_paths["gold_popularity_age"]).count())
        df_cust.unpersist()

        print(
            f"[B3] Saved popularity_global ({g_cnt} rows) & popularity_age ({a_cnt} rows) "
            f"for target_weeks={weeks}, cutoffs={verified_cutoffs}"
        )
        return {
            "io_paths": io_paths,
            "target_weeks": weeks,
            "verified_cutoffs": verified_cutoffs,
            "popularity_global_rows": g_cnt,
            "popularity_age_rows": a_cnt,
        }
    finally:
        if own_spark:
            spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Gold time-decayed popularity tables.")
    parser.add_argument("--target-weeks", nargs="+", type=int, default=[103, 104])
    parser.add_argument("--lookback-days", type=int, default=28)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    build_popularity_tables(
        target_weeks=args.target_weeks,
        lookback_days=args.lookback_days,
        top_k=args.top_k,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
