"""Evaluate L0 & L1 RecSys Baselines on Dev Week 103 and Final Test Week 104 (TASK-REC-01).

Strict Zero-Leakage Protocol:
- Reads precomputed Gold tables (`popularity_global`, `popularity_age`, `cooccurrence_all`)
  which only use `week_num < target_week`.
- Extracts user purchase history strictly before `week_start(target_week)` and verifies
  `max(t_dat)` using `validate_no_temporal_leakage()`.
- Evaluates only on Active Users of each `target_week` using `map_at_k(..., k=12)`,
  `recall_at_k(..., k=12)`, and `candidate_recall_at_k(..., k=100)`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session
from src.metrics.recsys_metrics import candidate_recall_at_k, map_at_k, recall_at_k
from src.recsys.baselines import (
    build_baseline_predictions,
    compute_user_cooccurrence_candidates,
    compute_user_repurchase_candidates,
)
from src.utils.config import get_model_config, get_paths_config
from src.utils.id_utils import hm_week_num_to_date_range, validate_no_temporal_leakage
from src.utils.seed import seed_everything


def resolve_eval_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> tuple[dict[str, str], Path]:
    """Resolve Silver/Gold inputs and JSON report output path for smoke vs full evaluation."""
    prod_out = Path(paths["reports"]["tables_dir"]) / "recsys_baselines_val.json"
    smoke_out = Path(paths["reports"]["tables_dir"]) / "recsys_baselines_val_smoke.json"

    if not smoke_test:
        io = {
            "silver_transactions": str(paths["lakehouse"]["silver"]["transactions"]),
            "silver_customers": str(paths["lakehouse"]["silver"]["customers"]),
            "gold_popularity_global": str(paths["lakehouse"]["gold"]["popularity_global"]),
            "gold_popularity_age": str(paths["lakehouse"]["gold"]["popularity_age"]),
            "gold_cooccurrence_all": str(paths["lakehouse"]["gold"]["cooccurrence_all"]),
        }
        out_path = Path(output_override) if output_override else prod_out
        return io, out_path

    smoke_base = str(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    io = {
        "silver_transactions": f"{smoke_base}/silver/transactions",
        "silver_customers": f"{smoke_base}/silver/customers",
        "gold_popularity_global": f"{smoke_base}/gold/popularity_global",
        "gold_popularity_age": f"{smoke_base}/gold/popularity_age",
        "gold_cooccurrence_all": f"{smoke_base}/gold/cooccurrence_all",
    }
    out_path = Path(output_override) if output_override else smoke_out
    if out_path.resolve() == prod_out.resolve():
        raise ValueError(f"Safety violation (A03): smoke run cannot overwrite '{prod_out}'.")
    return io, out_path


def evaluate_predictions_dict(
    ground_truth: dict[int, set[str]],
    preds: dict[int, list[str]],
) -> dict[str, float]:
    """Compute MAP@12, Recall@12, and Candidate Recall@100 over ground_truth users."""
    if not ground_truth:
        return {"map_at_12": 0.0, "recall_at_12": 0.0, "candidate_recall_at_100": 0.0}

    m12 = map_at_k(ground_truth, preds, k=12)
    r12 = sum(recall_at_k(items, preds.get(uid, []), k=12) for uid, items in ground_truth.items()) / len(
        ground_truth
    )
    cr100 = candidate_recall_at_k(ground_truth, preds, k=100)
    return {
        "map_at_12": round(float(m12), 6),
        "recall_at_12": round(float(r12), 6),
        "candidate_recall_at_100": round(float(cr100), 6),
    }


def run_recsys_baselines_eval(
    target_weeks: list[int] | None = None,
    repurchase_lookback_weeks: int = 8,
    smoke_test: bool = False,
    output_override: str | None = None,
    spark: Any = None,
) -> dict[str, Any]:
    """Evaluate L0 & L1 baselines across `target_weeks` (default Dev 103 & Final Test 104)."""
    from pyspark.sql import functions as F

    t_start = time.perf_counter()
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    rec_cfg = model_cfg["recsys"]
    decay_lambda = float(rec_cfg["popularity_decay_lambda"])
    rep_max_items = int(rec_cfg["repurchase_max_items"])
    max_basket_size = int(rec_cfg["cooccurrence_max_basket_size"])
    cand_pool_size = int(rec_cfg["candidate_pool_size"])

    weeks = target_weeks or [103, 104]
    paths = get_paths_config()
    io_paths, out_path = resolve_eval_paths(
        paths, smoke_test=smoke_test, output_override=output_override
    )

    own_spark = spark is None
    if own_spark:
        spark = build_spark_session("Eval_RecSys_Baselines")

    try:
        df_tx = spark.read.format("delta").load(io_paths["silver_transactions"])
        df_cust = spark.read.format("delta").load(io_paths["silver_customers"])
        df_pop_global = spark.read.format("delta").load(io_paths["gold_popularity_global"])
        df_pop_age = spark.read.format("delta").load(io_paths["gold_popularity_age"])
        df_cooc_all = spark.read.format("delta").load(io_paths["gold_cooccurrence_all"])

        weeks_report: dict[str, Any] = {}
        role_map = {103: "dev_model_selection", 104: "final_test_holdout"}

        for w in weeks:
            w_start, w_end = hm_week_num_to_date_range(w)
            df_gt_w = df_tx.filter(F.col("week_num") == w).select("customer_idx", "article_id").distinct()
            gt_pdf = df_gt_w.toPandas()

            if gt_pdf.empty:
                weeks_report[str(w)] = {
                    "split_role": role_map.get(w, "evaluation"),
                    "week_date_range": [w_start.isoformat(), w_end.isoformat()],
                    "max_feature_date_verified": None,
                    "num_eval_users": 0,
                    "cold_start_eval_users": 0,
                    "baselines": {
                        name: {"map_at_12": 0.0, "recall_at_12": 0.0, "candidate_recall_at_100": 0.0}
                        for name in (
                            "L0_global_pop",
                            "L0_age_pop",
                            "L1_repurchase",
                            "L1_cooccurrence",
                            "L1_hybrid_heuristic",
                        )
                    },
                }
                continue

            ground_truth: dict[int, set[str]] = defaultdict(set)
            for uid, aid in zip(gt_pdf["customer_idx"], gt_pdf["article_id"]):
                ground_truth[int(uid)].add(str(aid))
            eval_users = sorted(ground_truth.keys())

            df_eval_users = df_gt_w.select("customer_idx").distinct()

            # Cold-start users relative to entire history week_num < w
            hist_users_all = df_tx.filter(F.col("week_num") < w).select("customer_idx").distinct()
            cold_start_eval_users = int(
                df_eval_users.join(hist_users_all, on="customer_idx", how="left_anti").count()
            )

            # User age_buckets for eval users
            user_age_pdf = (
                df_eval_users.join(df_cust.select("customer_idx", "age_bucket"), on="customer_idx", how="left")
                .toPandas()
            )
            user_age_buckets = {
                int(uid): str(bucket or "")
                for uid, bucket in zip(user_age_pdf["customer_idx"], user_age_pdf["age_bucket"])
            }

            # Load history strictly within [w - lookback, w - 1] for eval users only
            min_hist_week = w - repurchase_lookback_weeks
            df_hist_w = (
                df_tx.filter((F.col("week_num") >= min_hist_week) & (F.col("week_num") < w))
                .join(df_eval_users, on="customer_idx", how="inner")
                .select("customer_idx", "article_id", "t_dat")
            )
            hist_pdf = df_hist_w.toPandas()

            max_feat_date_str: str | None = None
            if not hist_pdf.empty:
                max_dt = pd.to_datetime(hist_pdf["t_dat"]).dt.date.max()
                validate_no_temporal_leakage(max_dt, w)
                max_feat_date_str = max_dt.isoformat()

            # Load Gold tables for target_week = w
            pop_g_pdf = (
                df_pop_global.filter(F.col("target_week") == w)
                .orderBy(F.col("rank").asc())
                .select("article_id")
                .toPandas()
            )
            global_pop = pop_g_pdf["article_id"].astype(str).tolist()

            pop_a_pdf = (
                df_pop_age.filter(F.col("target_week") == w)
                .orderBy(F.col("age_bucket").asc(), F.col("rank").asc())
                .select("age_bucket", "article_id")
                .toPandas()
            )
            age_pop_map: dict[str, list[str]] = defaultdict(list)
            for b, aid in zip(pop_a_pdf["age_bucket"], pop_a_pdf["article_id"]):
                age_pop_map[str(b)].append(str(aid))

            cooc_pdf = (
                df_cooc_all.filter(F.col("target_week") == w)
                .orderBy(F.col("article_id").asc(), F.col("rank").asc())
                .select("article_id", "co_article_id", "cosine_score")
                .toPandas()
            )
            cooc_map: dict[str, list[tuple[str, float]]] = defaultdict(list)
            for aid, cid, cscore in zip(
                cooc_pdf["article_id"], cooc_pdf["co_article_id"], cooc_pdf["cosine_score"]
            ):
                cooc_map[str(aid)].append((str(cid), float(cscore)))

            repurchase_map = compute_user_repurchase_candidates(
                hist_pdf,
                target_week=w,
                decay_lambda=decay_lambda,
                max_items=rep_max_items,
            )
            cooc_cand_map = compute_user_cooccurrence_candidates(
                hist_pdf,
                cooc_map=cooc_map,
                target_week=w,
                decay_lambda=decay_lambda,
                recent_seed_items=10,
                max_items=cand_pool_size,
            )

            preds_by_model = build_baseline_predictions(
                eval_users=eval_users,
                user_age_buckets=user_age_buckets,
                global_pop=global_pop,
                age_pop_map=age_pop_map,
                repurchase_map=repurchase_map,
                cooc_cand_map=cooc_cand_map,
                max_candidates=cand_pool_size,
            )

            baseline_metrics = {
                model_name: evaluate_predictions_dict(ground_truth, preds)
                for model_name, preds in preds_by_model.items()
            }

            weeks_report[str(w)] = {
                "split_role": role_map.get(w, "evaluation"),
                "week_date_range": [w_start.isoformat(), w_end.isoformat()],
                "max_feature_date_verified": max_feat_date_str,
                "num_eval_users": len(eval_users),
                "cold_start_eval_users": cold_start_eval_users,
                "baselines": baseline_metrics,
            }

        elapsed_sec = round(time.perf_counter() - t_start, 3)
        report = {
            "seed": seed,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "smoke" if smoke_test else "full",
            "elapsed_sec": elapsed_sec,
            "config": {
                "popularity_decay_lambda": decay_lambda,
                "popularity_lookback_days": 28,
                "cooccurrence_lookback_weeks": 8,
                "cooccurrence_max_basket_size": max_basket_size,
                "repurchase_lookback_weeks": repurchase_lookback_weeks,
                "repurchase_max_items": rep_max_items,
                "candidate_pool_size": cand_pool_size,
            },
            "weeks": weeks_report,
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False, allow_nan=False)

        print(f"[TASK-REC-01] Baselines evaluation saved to {out_path} ({elapsed_sec:.2f}s)")
        return report
    finally:
        if own_spark:
            spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate L0 & L1 RecSys Baselines.")
    parser.add_argument("--target-weeks", nargs="+", type=int, default=[103, 104])
    parser.add_argument("--repurchase-lookback-weeks", type=int, default=8)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    run_recsys_baselines_eval(
        target_weeks=args.target_weeks,
        repurchase_lookback_weeks=args.repurchase_lookback_weeks,
        smoke_test=args.smoke_test,
        output_override=args.output,
    )


if __name__ == "__main__":
    main()
