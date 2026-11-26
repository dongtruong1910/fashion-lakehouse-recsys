"""Job B4: Daily Basket Co-occurrence Gold Tables (`cooccurrence_all` & `cooccurrence_outfit`).

Enforces:
- Strict temporal zero-leakage (`week_num < target_week` & `validate_no_temporal_leakage`).
- Skew protection via basket cap (`2 <= basket_size <= max_basket_size`, default 30).
- Outfit cross-category filtering via `outfit_complementary_groups` in `configs/class_mapping.yaml`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session
from src.utils.config import get_class_mapping_config, get_model_config, get_paths_config
from src.utils.id_utils import validate_no_temporal_leakage


def resolve_cooccurrence_io_paths(
    paths: dict[str, Any], smoke_test: bool = False
) -> dict[str, str]:
    """Resolve isolated Silver input and Gold output paths for smoke vs full runs."""
    prod_all = str(paths["lakehouse"]["gold"]["cooccurrence_all"])
    prod_outfit = str(paths["lakehouse"]["gold"]["cooccurrence_outfit"])

    if not smoke_test:
        return {
            "silver_transactions": str(paths["lakehouse"]["silver"]["transactions"]),
            "silver_articles": str(paths["lakehouse"]["silver"]["articles"]),
            "gold_cooccurrence_all": prod_all,
            "gold_cooccurrence_outfit": prod_outfit,
        }

    smoke_base = str(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_all = f"{smoke_base}/gold/cooccurrence_all"
    smoke_outfit = f"{smoke_base}/gold/cooccurrence_outfit"
    if Path(smoke_all).resolve() == Path(prod_all).resolve():
        raise ValueError("Safety violation (A03): smoke Gold path cannot equal production Gold path.")
    return {
        "silver_transactions": f"{smoke_base}/silver/transactions",
        "silver_articles": f"{smoke_base}/silver/articles",
        "gold_cooccurrence_all": smoke_all,
        "gold_cooccurrence_outfit": smoke_outfit,
    }


def filter_outfit_complementary_pairs(
    df_pairs: Any,
    df_articles: Any,
    complementary_groups: dict[str, list[str]],
    top_k: int = 20,
) -> Any:
    """Filter co-occurrence pairs to valid complementary garment categories and rank Top-K."""
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    art_a = df_articles.select(
        F.col("article_id").alias("article_id"),
        F.col("detector_class").alias("det_a"),
    )
    art_b = df_articles.select(
        F.col("article_id").alias("co_article_id"),
        F.col("detector_class").alias("det_b"),
    )

    allowed_expr = F.lit(False)
    for src_cls, dst_list in complementary_groups.items():
        valid_dsts = [d for d in dst_list if d != src_cls and d != "other"]
        if valid_dsts and src_cls != "other":
            allowed_expr = allowed_expr | (
                (F.col("det_a") == src_cls) & F.col("det_b").isin(valid_dsts)
            )

    w_out = Window.partitionBy("article_id").orderBy(
        F.col("cosine_score").desc(),
        F.col("cooc_cnt").desc(),
        F.col("co_article_id").asc(),
    )

    return (
        df_pairs.join(F.broadcast(art_a), on="article_id", how="inner")
        .join(F.broadcast(art_b), on="co_article_id", how="inner")
        .filter(
            (F.col("det_a") != F.col("det_b"))
            & (F.col("det_a") != "other")
            & (F.col("det_b") != "other")
            & allowed_expr
        )
        .withColumn("rank", F.row_number().over(w_out).cast("int"))
        .filter(F.col("rank") <= top_k)
        .select(
            "article_id",
            "co_article_id",
            F.col("det_a").alias("detector_class"),
            F.col("det_b").alias("co_detector_class"),
            "cooc_cnt",
            "cosine_score",
            "lift_score",
            "rank",
            "target_week",
        )
    )


def compute_cooccurrence_frames_for_week(
    df_tx: Any,
    df_articles: Any,
    target_week: int,
    complementary_groups: dict[str, list[str]],
    lookback_weeks: int = 8,
    max_basket_size: int = 30,
    top_k: int = 20,
    min_cooc: int = 2,
) -> tuple[Any, Any, dict[str, Any]]:
    """Compute `(cooccurrence_all_df, cooccurrence_outfit_df, week_stats)` for one `target_week`."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        DoubleType,
        IntegerType,
        LongType,
        ShortType,
        StringType,
        StructField,
        StructType,
    )
    from pyspark.sql.window import Window

    min_week = target_week - lookback_weeks
    df_hist = df_tx.filter((F.col("week_num") >= min_week) & (F.col("week_num") < target_week))
    max_t_dat = df_hist.agg(F.max("t_dat").alias("max_t_dat")).collect()[0]["max_t_dat"]

    spark = df_tx.sparkSession

    def _empty_all() -> Any:
        return spark.range(0).select(
            F.lit("").cast("string").alias("article_id"),
            F.lit("").cast("string").alias("co_article_id"),
            F.lit(0).cast("long").alias("cooc_cnt"),
            F.lit(0.0).cast("double").alias("cosine_score"),
            F.lit(0.0).cast("double").alias("lift_score"),
            F.lit(0).cast("int").alias("rank"),
            F.lit(target_week).cast("smallint").alias("target_week"),
        )

    def _empty_outfit() -> Any:
        return spark.range(0).select(
            F.lit("").cast("string").alias("article_id"),
            F.lit("").cast("string").alias("co_article_id"),
            F.lit("").cast("string").alias("detector_class"),
            F.lit("").cast("string").alias("co_detector_class"),
            F.lit(0).cast("long").alias("cooc_cnt"),
            F.lit(0.0).cast("double").alias("cosine_score"),
            F.lit(0.0).cast("double").alias("lift_score"),
            F.lit(0).cast("int").alias("rank"),
            F.lit(target_week).cast("smallint").alias("target_week"),
        )

    if max_t_dat is None:
        return (
            _empty_all(),
            _empty_outfit(),
            {
                "max_feature_date": None,
                "total_baskets": 0,
                "kept_baskets": 0,
                "dropped_oversize_baskets": 0,
            },
        )

    validate_no_temporal_leakage(max_t_dat, target_week)

    # Deduplicate daily basket (customer_idx, t_dat, article_id)
    baskets_raw = df_hist.select("customer_idx", "t_dat", "article_id").distinct()
    w_basket = Window.partitionBy("customer_idx", "t_dat")
    baskets_sized = baskets_raw.withColumn("basket_size", F.count("article_id").over(w_basket)).cache()

    basket_stats_df = baskets_sized.select("customer_idx", "t_dat", "basket_size").distinct()
    agg_baskets = basket_stats_df.agg(
        F.count(F.lit(1)).alias("total_baskets"),
        F.sum(F.when((F.col("basket_size") >= 2) & (F.col("basket_size") <= max_basket_size), 1).otherwise(0)).alias(
            "kept_baskets"
        ),
        F.sum(F.when(F.col("basket_size") > max_basket_size, 1).otherwise(0)).alias("dropped_oversize_baskets"),
    ).collect()[0]

    total_baskets = int(agg_baskets["total_baskets"] or 0)
    kept_baskets = int(agg_baskets["kept_baskets"] or 0)
    dropped_oversize = int(agg_baskets["dropped_oversize_baskets"] or 0)

    baskets_kept = (
        baskets_sized.filter((F.col("basket_size") >= 2) & (F.col("basket_size") <= max_basket_size))
        .select("customer_idx", "t_dat", "article_id")
        .cache()
    )
    baskets_sized.unpersist()

    if kept_baskets == 0:
        baskets_kept.unpersist()
        return (
            _empty_all(),
            _empty_outfit(),
            {
                "max_feature_date": str(max_t_dat),
                "total_baskets": total_baskets,
                "kept_baskets": 0,
                "dropped_oversize_baskets": dropped_oversize,
            },
        )

    item_counts = baskets_kept.groupBy("article_id").agg(F.count(F.lit(1)).cast("long").alias("item_basket_cnt"))

    a = baskets_kept.alias("a")
    b = baskets_kept.alias("b")
    pairs = (
        a.join(
            b,
            (F.col("a.customer_idx") == F.col("b.customer_idx"))
            & (F.col("a.t_dat") == F.col("b.t_dat"))
            & (F.col("a.article_id") != F.col("b.article_id")),
            how="inner",
        )
        .groupBy(F.col("a.article_id").alias("article_id"), F.col("b.article_id").alias("co_article_id"))
        .agg(F.count(F.lit(1)).cast("long").alias("cooc_cnt"))
        .filter(F.col("cooc_cnt") >= min_cooc)
    )

    cnt_a = item_counts.select(
        F.col("article_id").alias("article_id"),
        F.col("item_basket_cnt").alias("cnt_a"),
    )
    cnt_b = item_counts.select(
        F.col("article_id").alias("co_article_id"),
        F.col("item_basket_cnt").alias("cnt_b"),
    )

    pairs_scored = (
        pairs.join(cnt_a, on="article_id", how="inner")
        .join(cnt_b, on="co_article_id", how="inner")
        .withColumn(
            "cosine_score",
            F.col("cooc_cnt").cast("double") / F.sqrt(F.col("cnt_a").cast("double") * F.col("cnt_b").cast("double")),
        )
        .withColumn(
            "lift_score",
            (F.col("cooc_cnt").cast("double") * F.lit(float(kept_baskets)))
            / (F.col("cnt_a").cast("double") * F.col("cnt_b").cast("double")),
        )
        .withColumn("target_week", F.lit(target_week).cast("smallint"))
        .cache()
    )
    baskets_kept.unpersist()

    w_all = Window.partitionBy("article_id").orderBy(
        F.col("cosine_score").desc(),
        F.col("cooc_cnt").desc(),
        F.col("co_article_id").asc(),
    )
    cooc_all = (
        pairs_scored.withColumn("rank", F.row_number().over(w_all).cast("int"))
        .filter(F.col("rank") <= top_k)
        .select("article_id", "co_article_id", "cooc_cnt", "cosine_score", "lift_score", "rank", "target_week")
    )

    cooc_outfit = filter_outfit_complementary_pairs(
        df_pairs=pairs_scored,
        df_articles=df_articles,
        complementary_groups=complementary_groups,
        top_k=top_k,
    )

    # Materialize outputs before unpersisting pairs_scored? Returning lazy frames; caller writes them.
    week_stats = {
        "max_feature_date": str(max_t_dat),
        "total_baskets": total_baskets,
        "kept_baskets": kept_baskets,
        "dropped_oversize_baskets": dropped_oversize,
    }
    return cooc_all, cooc_outfit, week_stats


def build_cooccurrence_tables(
    target_weeks: list[int] | None = None,
    lookback_weeks: int = 8,
    max_basket_size: int | None = None,
    top_k: int | None = None,
    min_cooc: int | None = None,
    smoke_test: bool = False,
    spark: Any = None,
) -> dict[str, Any]:
    """Compute and write `gold/cooccurrence_all` and `gold/cooccurrence_outfit` Delta tables."""
    weeks = target_weeks or [103, 104]
    paths = get_paths_config()
    model_cfg = get_model_config()["recsys"]
    class_cfg = get_class_mapping_config()

    cap = max_basket_size if max_basket_size is not None else int(model_cfg["cooccurrence_max_basket_size"])
    k = top_k if top_k is not None else int(model_cfg["cooccurrence_top_k_per_item"])
    min_cnt = min_cooc if min_cooc is not None else (1 if smoke_test else 2)
    comp_groups: dict[str, list[str]] = class_cfg["outfit_complementary_groups"]

    io_paths = resolve_cooccurrence_io_paths(paths, smoke_test=smoke_test)

    own_spark = spark is None
    if own_spark:
        spark = build_spark_session("B4_Cooccurrence_Gold")

    try:
        df_tx = spark.read.format("delta").load(io_paths["silver_transactions"])
        df_art = spark.read.format("delta").load(io_paths["silver_articles"]).cache()

        all_frames = []
        outfit_frames = []
        week_stats_map: dict[int, dict[str, Any]] = {}

        for w in weeks:
            c_all, c_out, w_stats = compute_cooccurrence_frames_for_week(
                df_tx=df_tx,
                df_articles=df_art,
                target_week=w,
                complementary_groups=comp_groups,
                lookback_weeks=lookback_weeks,
                max_basket_size=cap,
                top_k=k,
                min_cooc=min_cnt,
            )
            week_stats_map[w] = w_stats
            all_frames.append(c_all)
            outfit_frames.append(c_out)

        union_all = all_frames[0]
        for f in all_frames[1:]:
            union_all = union_all.unionByName(f)

        union_outfit = outfit_frames[0]
        for f in outfit_frames[1:]:
            union_outfit = union_outfit.unionByName(f)

        union_all.write.format("delta").partitionBy("target_week").mode("overwrite").option(
            "overwriteSchema", "true"
        ).save(io_paths["gold_cooccurrence_all"])

        union_outfit.write.format("delta").partitionBy("target_week").mode("overwrite").option(
            "overwriteSchema", "true"
        ).save(io_paths["gold_cooccurrence_outfit"])

        all_cnt = int(spark.read.format("delta").load(io_paths["gold_cooccurrence_all"]).count())
        out_cnt = int(spark.read.format("delta").load(io_paths["gold_cooccurrence_outfit"]).count())
        df_art.unpersist()

        print(
            f"[B4] Saved cooccurrence_all ({all_cnt} rows) & cooccurrence_outfit ({out_cnt} rows); "
            f"basket_stats={week_stats_map}"
        )
        return {
            "io_paths": io_paths,
            "target_weeks": weeks,
            "week_stats": week_stats_map,
            "cooccurrence_all_rows": all_cnt,
            "cooccurrence_outfit_rows": out_cnt,
        }
    finally:
        if own_spark:
            spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Gold daily-basket co-occurrence tables.")
    parser.add_argument("--target-weeks", nargs="+", type=int, default=[103, 104])
    parser.add_argument("--lookback-weeks", type=int, default=8)
    parser.add_argument("--max-basket-size", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-cooc", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    build_cooccurrence_tables(
        target_weeks=args.target_weeks,
        lookback_weeks=args.lookback_weeks,
        max_basket_size=args.max_basket_size,
        top_k=args.top_k,
        min_cooc=args.min_cooc,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
