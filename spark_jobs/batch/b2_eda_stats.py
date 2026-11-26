"""Job B2: PySpark Big Data EDA on Silver Delta Lake (TASK-BD-02).

Computes five quantitative EDA groups over the Silver Delta tables:
1. dataset_overview
2. long_tail_analysis (concentration, quantiles, Gini coefficient)
3. repurchase_analysis (exact article, same product_code, gap days, by index_group_name)
4. cold_start_analysis (Dev Week 103 & Final Test Week 104)
5. demographics_and_temporal (age_bucket, detector_class top-10, last 10 weeks)

Golden Rules:
- #1 Zero Hallucinated Metrics: every number is computed from Silver Delta + seed/timestamp.
- #6 Smoke-Test Isolation: `--smoke-test` reads from `data/lakehouse_smoke/silver/`
  and writes to `reports/tables/eda_summary_smoke.json` (never overwrites production report).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session
from src.utils.config import get_model_config, get_paths_config
from src.utils.id_utils import hm_week_num_to_date_range
from src.utils.seed import seed_everything


def resolve_eda_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> tuple[dict[str, str], Path]:
    """Resolve isolated Silver input paths and output JSON path for smoke vs full runs."""
    prod_output = Path(paths["reports"]["tables_dir"]) / "eda_summary.json"
    smoke_output = Path(paths["reports"]["tables_dir"]) / "eda_summary_smoke.json"

    if not smoke_test:
        silver_paths = {
            "articles": str(paths["lakehouse"]["silver"]["articles"]),
            "customers": str(paths["lakehouse"]["silver"]["customers"]),
            "transactions": str(paths["lakehouse"]["silver"]["transactions"]),
        }
        out_path = Path(output_override) if output_override else prod_output
        return silver_paths, out_path

    smoke_base = str(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    silver_paths = {
        "articles": f"{smoke_base}/silver/articles",
        "customers": f"{smoke_base}/silver/customers",
        "transactions": f"{smoke_base}/silver/transactions",
    }
    out_path = Path(output_override) if output_override else smoke_output
    if out_path.resolve() == prod_output.resolve():
        raise ValueError(
            f"Safety violation (A03): smoke run cannot overwrite production EDA report '{prod_output}'."
        )
    return silver_paths, out_path


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    fval = float(val)
    if not math.isfinite(fval):
        return default
    return fval


def _safe_round(val: Any, digits: int = 6, default: float = 0.0) -> float:
    return round(_safe_float(val, default=default), digits)


def _compute_gini_from_spark(df_counts: Any, count_col: str = "tx_cnt") -> float:
    """Compute exact Gini coefficient in Spark SQL without collecting large arrays."""
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    n_row = df_counts.agg(
        F.count(F.lit(1)).alias("n"),
        F.sum(F.col(count_col).cast("double")).alias("total_sum"),
    ).collect()[0]
    n = int(n_row["n"] or 0)
    total_sum = float(n_row["total_sum"] or 0.0)
    if n <= 1 or total_sum <= 0.0:
        return 0.0

    w = Window.orderBy(F.col(count_col).asc())
    weighted = (
        df_counts.withColumn("_idx", F.row_number().over(w).cast("double"))
        .agg(F.sum(F.col("_idx") * F.col(count_col).cast("double")).alias("weighted_sum"))
        .collect()[0]["weighted_sum"]
    )
    gini = (2.0 * float(weighted)) / (n * total_sum) - (n + 1.0) / n
    return max(0.0, min(1.0, gini))


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively ensure no NaN/Inf floats exist before json.dump(..., allow_nan=False)."""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in EDA report: {obj!r}")
        return obj
    return obj


def run_eda_stats(
    smoke_test: bool = False,
    output_override: str | None = None,
    spark: Any = None,
) -> dict[str, Any]:
    """Execute PySpark Big Data EDA across Silver Delta Lake tables and write summary JSON."""
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    t_start = time.perf_counter()
    seed = int(get_model_config().get("seed", 42))
    seed_everything(seed)

    paths = get_paths_config()
    silver_paths, out_path = resolve_eda_paths(
        paths, smoke_test=smoke_test, output_override=output_override
    )

    own_spark = spark is None
    if own_spark:
        spark = build_spark_session("B2_EDA_Stats")

    try:
        df_articles = spark.read.format("delta").load(silver_paths["articles"]).cache()
        df_customers = spark.read.format("delta").load(silver_paths["customers"]).cache()
        df_tx = spark.read.format("delta").load(silver_paths["transactions"])

        # ------------------------------------------------------------------
        # 1. Dataset Overview
        # ------------------------------------------------------------------
        articles_count = int(df_articles.count())
        customers_count = int(df_customers.count())

        tx_overview_row = df_tx.agg(
            F.count(F.lit(1)).alias("tx_cnt"),
            F.countDistinct("customer_idx").alias("active_customers"),
            F.countDistinct("article_id").alias("sold_articles"),
            F.min("t_dat").alias("min_t_dat"),
            F.max("t_dat").alias("max_t_dat"),
            F.min("week_num").alias("min_week_num"),
            F.max("week_num").alias("max_week_num"),
        ).collect()[0]

        tx_count = int(tx_overview_row["tx_cnt"] or 0)
        active_customers_total = int(tx_overview_row["active_customers"] or 0)
        sold_articles_total = int(tx_overview_row["sold_articles"] or 0)

        channel_rows = (
            df_tx.groupBy("sales_channel_id")
            .agg(F.count(F.lit(1)).alias("cnt"))
            .collect()
        )
        channel_map = {int(r["sales_channel_id"]): int(r["cnt"]) for r in channel_rows}
        store_cnt = channel_map.get(1, 0)
        online_cnt = channel_map.get(2, 0)

        dataset_overview = {
            "articles_count": articles_count,
            "customers_count": customers_count,
            "transactions_count": tx_count,
            "active_customers_total": active_customers_total,
            "inactive_customers_total": max(0, customers_count - active_customers_total),
            "active_customers_ratio": _safe_round(
                active_customers_total / customers_count if customers_count > 0 else 0.0
            ),
            "sold_articles_total": sold_articles_total,
            "zero_sales_articles": max(0, articles_count - sold_articles_total),
            "sold_articles_ratio": _safe_round(
                sold_articles_total / articles_count if articles_count > 0 else 0.0
            ),
            "min_t_dat": str(tx_overview_row["min_t_dat"]) if tx_overview_row["min_t_dat"] else None,
            "max_t_dat": str(tx_overview_row["max_t_dat"]) if tx_overview_row["max_t_dat"] else None,
            "min_week_num": (
                int(tx_overview_row["min_week_num"])
                if tx_overview_row["min_week_num"] is not None
                else None
            ),
            "max_week_num": (
                int(tx_overview_row["max_week_num"])
                if tx_overview_row["max_week_num"] is not None
                else None
            ),
            "sales_channel_distribution": {
                "store_1": {
                    "count": store_cnt,
                    "pct": _safe_round(100.0 * store_cnt / tx_count if tx_count > 0 else 0.0, 4),
                },
                "online_2": {
                    "count": online_cnt,
                    "pct": _safe_round(100.0 * online_cnt / tx_count if tx_count > 0 else 0.0, 4),
                },
            },
        }

        # ------------------------------------------------------------------
        # 2. Long-Tail Analysis
        # ------------------------------------------------------------------
        item_sales = (
            df_tx.groupBy("article_id")
            .agg(F.count(F.lit(1)).alias("tx_cnt"))
            .cache()
        )
        sold_n = int(item_sales.count())

        # Rank sold articles descending by tx_cnt for top X% concentration
        w_desc = Window.orderBy(F.col("tx_cnt").desc(), F.col("article_id").asc())
        item_ranked = item_sales.withColumn("_rank", F.row_number().over(w_desc))

        k1 = max(1, math.ceil(0.01 * sold_n)) if sold_n > 0 else 0
        k5 = max(1, math.ceil(0.05 * sold_n)) if sold_n > 0 else 0
        k10 = max(1, math.ceil(0.10 * sold_n)) if sold_n > 0 else 0
        k20 = max(1, math.ceil(0.20 * sold_n)) if sold_n > 0 else 0

        conc_row = item_ranked.agg(
            F.sum(F.when(F.col("_rank") <= k1, F.col("tx_cnt")).otherwise(0)).alias("top_1_sum"),
            F.sum(F.when(F.col("_rank") <= k5, F.col("tx_cnt")).otherwise(0)).alias("top_5_sum"),
            F.sum(F.when(F.col("_rank") <= k10, F.col("tx_cnt")).otherwise(0)).alias("top_10_sum"),
            F.sum(F.when(F.col("_rank") <= k20, F.col("tx_cnt")).otherwise(0)).alias("top_20_sum"),
        ).collect()[0]

        item_quantiles = item_sales.agg(
            F.percentile_approx("tx_cnt", [0.5, 0.9, 0.99], 10000).alias("q"),
            F.max("tx_cnt").alias("max_cnt"),
            F.avg("tx_cnt").alias("mean_cnt"),
        ).collect()[0]
        iq = item_quantiles["q"] or [0, 0, 0]

        gini_sold = _compute_gini_from_spark(item_sales, "tx_cnt")
        all_art_sales = df_articles.select("article_id").join(
            item_sales, on="article_id", how="left"
        ).select(F.coalesce(F.col("tx_cnt"), F.lit(0)).alias("tx_cnt"))
        gini_all = _compute_gini_from_spark(all_art_sales, "tx_cnt")
        item_sales.unpersist()

        cust_sales = df_tx.groupBy("customer_idx").agg(F.count(F.lit(1)).alias("tx_cnt"))
        cust_quantiles = cust_sales.agg(
            F.percentile_approx("tx_cnt", [0.5, 0.9, 0.99], 10000).alias("q"),
            F.max("tx_cnt").alias("max_cnt"),
            F.avg("tx_cnt").alias("mean_cnt"),
        ).collect()[0]
        cq = cust_quantiles["q"] or [0, 0, 0]

        denom_tx = float(tx_count) if tx_count > 0 else 1.0
        long_tail_analysis = {
            "sold_articles_basis": sold_n,
            "top_article_tx_share_pct": {
                "top_1_pct_articles": _safe_round(100.0 * float(conc_row["top_1_sum"] or 0) / denom_tx, 4),
                "top_5_pct_articles": _safe_round(100.0 * float(conc_row["top_5_sum"] or 0) / denom_tx, 4),
                "top_10_pct_articles": _safe_round(100.0 * float(conc_row["top_10_sum"] or 0) / denom_tx, 4),
                "top_20_pct_articles": _safe_round(100.0 * float(conc_row["top_20_sum"] or 0) / denom_tx, 4),
            },
            "top_article_counts": {"k_1pct": k1, "k_5pct": k5, "k_10pct": k10, "k_20pct": k20},
            "purchases_per_sold_article": {
                "p50": int(iq[0]) if len(iq) > 0 else 0,
                "p90": int(iq[1]) if len(iq) > 1 else 0,
                "p99": int(iq[2]) if len(iq) > 2 else 0,
                "max": int(item_quantiles["max_cnt"] or 0),
                "mean": _safe_round(item_quantiles["mean_cnt"], 4),
            },
            "gini_sold_articles": _safe_round(gini_sold, 6),
            "gini_all_catalog_articles": _safe_round(gini_all, 6),
            "transactions_per_active_customer": {
                "p50": int(cq[0]) if len(cq) > 0 else 0,
                "p90": int(cq[1]) if len(cq) > 1 else 0,
                "p99": int(cq[2]) if len(cq) > 2 else 0,
                "max": int(cust_quantiles["max_cnt"] or 0),
                "mean": _safe_round(cust_quantiles["mean_cnt"], 4),
            },
        }

        # ------------------------------------------------------------------
        # 3. Repurchase Analysis
        # ------------------------------------------------------------------
        df_tx_art = df_tx.join(
            F.broadcast(df_articles.select("article_id", "product_code", "index_group_name", "detector_class")),
            on="article_id",
            how="left",
        )

        w_art = Window.partitionBy("customer_idx", "article_id").orderBy("t_dat")
        w_pcode = Window.partitionBy("customer_idx", "product_code").orderBy("t_dat")

        df_rep = (
            df_tx_art
            .withColumn("_art_rn", F.row_number().over(w_art))
            .withColumn("_art_prev_dat", F.lag("t_dat").over(w_art))
            .withColumn("_art_first_dat", F.min("t_dat").over(Window.partitionBy("customer_idx", "article_id")))
            .withColumn("_art_gap_days", F.datediff(F.col("t_dat"), F.col("_art_prev_dat")))
            .withColumn("_pcode_rn", F.row_number().over(w_pcode))
            .withColumn("_pcode_first_dat", F.min("t_dat").over(Window.partitionBy("customer_idx", "product_code")))
        )

        rep_agg = df_rep.agg(
            F.count(F.lit(1)).alias("total_tx"),
            F.sum(F.when(F.col("_art_rn") > 1, 1).otherwise(0)).alias("art_rep_same_or_earlier"),
            F.sum(F.when(F.col("_art_first_dat") < F.col("t_dat"), 1).otherwise(0)).alias("art_rep_strictly_earlier"),
            F.sum(F.when(F.col("_pcode_rn") > 1, 1).otherwise(0)).alias("pcode_rep_same_or_earlier"),
            F.sum(F.when(F.col("_pcode_first_dat") < F.col("t_dat"), 1).otherwise(0)).alias("pcode_rep_strictly_earlier"),
        ).collect()[0]

        rep_total = int(rep_agg["total_tx"] or 0)
        rep_denom = float(rep_total) if rep_total > 0 else 1.0

        gap_agg = (
            df_rep.filter(F.col("_art_gap_days") > 0)
            .agg(
                F.count(F.lit(1)).alias("gap_cnt"),
                F.percentile_approx("_art_gap_days", [0.25, 0.5, 0.75], 10000).alias("q"),
                F.avg("_art_gap_days").alias("mean_gap"),
            )
            .collect()[0]
        )
        gq = gap_agg["q"] or [0, 0, 0]

        idx_rows = (
            df_rep.groupBy("index_group_name")
            .agg(
                F.count(F.lit(1)).alias("total_tx"),
                F.sum(F.when(F.col("_art_rn") > 1, 1).otherwise(0)).alias("art_same_or_earlier"),
                F.sum(F.when(F.col("_art_first_dat") < F.col("t_dat"), 1).otherwise(0)).alias("art_strictly_earlier"),
                F.sum(F.when(F.col("_pcode_rn") > 1, 1).otherwise(0)).alias("pcode_same_or_earlier"),
                F.sum(F.when(F.col("_pcode_first_dat") < F.col("t_dat"), 1).otherwise(0)).alias("pcode_strictly_earlier"),
            )
            .orderBy(F.col("total_tx").desc())
            .collect()
        )
        repurchase_by_index_group = []
        for r in idx_rows:
            g_tot = int(r["total_tx"] or 0)
            g_den = float(g_tot) if g_tot > 0 else 1.0
            repurchase_by_index_group.append(
                {
                    "index_group_name": str(r["index_group_name"] or "Unknown"),
                    "total_transactions": g_tot,
                    "exact_article_same_or_earlier_rate": _safe_round(
                        int(r["art_same_or_earlier"] or 0) / g_den, 6
                    ),
                    "exact_article_strictly_earlier_rate": _safe_round(
                        int(r["art_strictly_earlier"] or 0) / g_den, 6
                    ),
                    "same_product_code_same_or_earlier_rate": _safe_round(
                        int(r["pcode_same_or_earlier"] or 0) / g_den, 6
                    ),
                    "same_product_code_strictly_earlier_rate": _safe_round(
                        int(r["pcode_strictly_earlier"] or 0) / g_den, 6
                    ),
                }
            )

        repurchase_analysis = {
            "exact_article_repurchase_rate": {
                "same_or_earlier": _safe_round(int(rep_agg["art_rep_same_or_earlier"] or 0) / rep_denom, 6),
                "strictly_earlier_day": _safe_round(int(rep_agg["art_rep_strictly_earlier"] or 0) / rep_denom, 6),
                "same_or_earlier_count": int(rep_agg["art_rep_same_or_earlier"] or 0),
                "strictly_earlier_day_count": int(rep_agg["art_rep_strictly_earlier"] or 0),
            },
            "same_product_code_repurchase_rate": {
                "same_or_earlier": _safe_round(int(rep_agg["pcode_rep_same_or_earlier"] or 0) / rep_denom, 6),
                "strictly_earlier_day": _safe_round(int(rep_agg["pcode_rep_strictly_earlier"] or 0) / rep_denom, 6),
                "same_or_earlier_count": int(rep_agg["pcode_rep_same_or_earlier"] or 0),
                "strictly_earlier_day_count": int(rep_agg["pcode_rep_strictly_earlier"] or 0),
            },
            "repurchase_gap_days": {
                "positive_gap_count": int(gap_agg["gap_cnt"] or 0),
                "p25": float(gq[0]) if len(gq) > 0 else 0.0,
                "p50": float(gq[1]) if len(gq) > 1 else 0.0,
                "p75": float(gq[2]) if len(gq) > 2 else 0.0,
                "mean": _safe_round(gap_agg["mean_gap"], 4),
            },
            "repurchase_by_index_group": repurchase_by_index_group,
        }

        # ------------------------------------------------------------------
        # 4. Cold-Start Analysis (Dev Week 103 & Final Test Week 104)
        # ------------------------------------------------------------------
        cold_start_analysis: dict[str, Any] = {}
        for target_week, split_role in ((103, "dev_model_selection"), (104, "final_test_holdout")):
            w_start, w_end = hm_week_num_to_date_range(target_week)
            df_w = df_tx.filter(F.col("week_num") == target_week).cache()
            w_tx_cnt = int(df_w.count())
            if w_tx_cnt == 0:
                cold_start_analysis[str(target_week)] = {
                    "split_role": split_role,
                    "week_date_range": [w_start.isoformat(), w_end.isoformat()],
                    "total_transactions": 0,
                    "active_users": 0,
                    "cold_start_users_count": 0,
                    "cold_start_users_ratio": 0.0,
                    "unique_items_purchased": 0,
                    "cold_start_items_count": 0,
                    "cold_start_items_ratio": 0.0,
                    "cold_start_item_tx_count": 0,
                    "cold_start_item_tx_ratio": 0.0,
                }
                df_w.unpersist()
                continue

            df_hist = df_tx.filter(F.col("week_num") < target_week)
            hist_users = df_hist.select("customer_idx").distinct()
            hist_items = df_hist.select("article_id").distinct()

            w_users = df_w.select("customer_idx").distinct()
            w_items = df_w.select("article_id").distinct()

            active_users = int(w_users.count())
            cold_users = int(w_users.join(hist_users, on="customer_idx", how="left_anti").count())

            unique_items = int(w_items.count())
            cold_items_df = w_items.join(hist_items, on="article_id", how="left_anti").cache()
            cold_items = int(cold_items_df.count())
            cold_item_tx = int(df_w.join(F.broadcast(cold_items_df), on="article_id", how="inner").count())
            cold_items_df.unpersist()
            df_w.unpersist()

            cold_start_analysis[str(target_week)] = {
                "split_role": split_role,
                "week_date_range": [w_start.isoformat(), w_end.isoformat()],
                "total_transactions": w_tx_cnt,
                "active_users": active_users,
                "cold_start_users_count": cold_users,
                "cold_start_users_ratio": _safe_round(cold_users / active_users if active_users > 0 else 0.0, 6),
                "unique_items_purchased": unique_items,
                "cold_start_items_count": cold_items,
                "cold_start_items_ratio": _safe_round(cold_items / unique_items if unique_items > 0 else 0.0, 6),
                "cold_start_item_tx_count": cold_item_tx,
                "cold_start_item_tx_ratio": _safe_round(cold_item_tx / w_tx_cnt if w_tx_cnt > 0 else 0.0, 6),
            }

        # ------------------------------------------------------------------
        # 5. Demographics & Temporal
        # ------------------------------------------------------------------
        cust_bucket_rows = (
            df_customers.groupBy("age_bucket")
            .agg(F.count(F.lit(1)).alias("customers_count"))
            .collect()
        )
        cust_bucket_map = {str(r["age_bucket"]): int(r["customers_count"]) for r in cust_bucket_rows}

        tx_bucket_rows = (
            df_tx.join(df_customers.select("customer_idx", "age_bucket"), on="customer_idx", how="left")
            .groupBy("age_bucket")
            .agg(F.count(F.lit(1)).alias("tx_count"))
            .collect()
        )
        tx_bucket_map = {str(r["age_bucket"]): int(r["tx_count"]) for r in tx_bucket_rows}

        age_order = ["16-22", "23-30", "31-45", "46+"]
        all_buckets = [b for b in age_order if b in cust_bucket_map or b in tx_bucket_map]
        for b in sorted(set(cust_bucket_map.keys()) | set(tx_bucket_map.keys())):
            if b not in all_buckets:
                all_buckets.append(b)

        age_bucket_distribution = []
        for b in all_buckets:
            cc = cust_bucket_map.get(b, 0)
            tc = tx_bucket_map.get(b, 0)
            age_bucket_distribution.append(
                {
                    "age_bucket": b,
                    "customers_count": cc,
                    "customers_pct": _safe_round(100.0 * cc / customers_count if customers_count > 0 else 0.0, 4),
                    "transactions_count": tc,
                    "transactions_pct": _safe_round(100.0 * tc / tx_count if tx_count > 0 else 0.0, 4),
                }
            )

        det_cat_rows = (
            df_articles.groupBy("detector_class")
            .agg(F.count(F.lit(1)).alias("articles_count"))
            .orderBy(F.col("articles_count").desc())
            .limit(10)
            .collect()
        )
        top_10_detector_by_catalog = [
            {
                "detector_class": str(r["detector_class"]),
                "articles_count": int(r["articles_count"]),
                "pct": _safe_round(
                    100.0 * int(r["articles_count"]) / articles_count if articles_count > 0 else 0.0, 4
                ),
            }
            for r in det_cat_rows
        ]

        det_tx_rows = (
            df_tx_art.groupBy("detector_class")
            .agg(F.count(F.lit(1)).alias("transactions_count"))
            .orderBy(F.col("transactions_count").desc())
            .limit(10)
            .collect()
        )
        top_10_detector_by_tx = [
            {
                "detector_class": str(r["detector_class"]),
                "transactions_count": int(r["transactions_count"]),
                "pct": _safe_round(
                    100.0 * int(r["transactions_count"]) / tx_count if tx_count > 0 else 0.0, 4
                ),
            }
            for r in det_tx_rows
        ]

        last_10_rows = (
            df_tx.filter((F.col("week_num") >= 95) & (F.col("week_num") <= 104))
            .groupBy("week_num")
            .agg(
                F.count(F.lit(1)).alias("total_transactions"),
                F.countDistinct("customer_idx").alias("active_users"),
            )
            .orderBy(F.col("week_num").asc())
            .collect()
        )
        last_10_map = {
            int(r["week_num"]): {
                "total_transactions": int(r["total_transactions"]),
                "active_users": int(r["active_users"]),
            }
            for r in last_10_rows
        }
        last_10_weeks = []
        for wk in range(95, 105):
            ws, we = hm_week_num_to_date_range(wk)
            entry = last_10_map.get(wk, {"total_transactions": 0, "active_users": 0})
            last_10_weeks.append(
                {
                    "week_num": wk,
                    "week_start": ws.isoformat(),
                    "week_end": we.isoformat(),
                    "total_transactions": entry["total_transactions"],
                    "active_users": entry["active_users"],
                }
            )

        demographics_and_temporal = {
            "age_bucket_distribution": age_bucket_distribution,
            "top_10_detector_class_by_catalog": top_10_detector_by_catalog,
            "top_10_detector_class_by_transactions": top_10_detector_by_tx,
            "last_10_weeks_95_to_104": last_10_weeks,
        }

        df_articles.unpersist()
        df_customers.unpersist()

        elapsed_sec = round(time.perf_counter() - t_start, 3)
        report = {
            "seed": seed,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "smoke" if smoke_test else "full",
            "elapsed_sec": elapsed_sec,
            "input_paths": silver_paths,
            "dataset_overview": dataset_overview,
            "long_tail_analysis": long_tail_analysis,
            "repurchase_analysis": repurchase_analysis,
            "cold_start_analysis": cold_start_analysis,
            "demographics_and_temporal": demographics_and_temporal,
        }
        report = _sanitize_for_json(report)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False, allow_nan=False)

        print(f"[TASK-BD-02] EDA summary saved to {out_path} (mode={report['mode']}, {elapsed_sec:.2f}s)")
        return report
    finally:
        if own_spark:
            spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="PySpark Big Data EDA on Silver Delta Lake.")
    parser.add_argument("--smoke-test", action="store_true", help="Run on isolated smoke lakehouse.")
    parser.add_argument("--output", type=str, default=None, help="Optional output JSON path.")
    args = parser.parse_args()
    run_eda_stats(smoke_test=args.smoke_test, output_override=args.output)


if __name__ == "__main__":
    main()
