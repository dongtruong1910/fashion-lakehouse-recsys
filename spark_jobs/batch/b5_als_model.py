"""Job B5 (TASK-REC-02): Spark MLlib Implicit ALS (`L2`) + GPU Top-K Evaluation.

Trains pure Catalyst-JVM Spark MLlib Implicit ALS per `target_week` with strict
`validate_no_temporal_leakage()` and evaluates `L2_als_pure` vs `L2_als_with_age_pop_fallback`
on Dev Week 103 and Final Test Week 104 via `torch.topk` on RTX 4060 GPU.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session
from src.metrics.recsys_metrics import candidate_recall_at_k, map_at_k, recall_at_k
from src.recsys.baselines import fill_candidates_with_fallback
from src.utils.config import get_model_config, get_paths_config
from src.utils.id_utils import (
    hm_week_num_to_date_range,
    normalize_article_id,
    validate_no_temporal_leakage,
)
from src.utils.seed import seed_everything


def resolve_als_io_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> dict[str, str]:
    """Resolve Silver/Gold I/O paths and JSON report output path with strict smoke isolation (A03)."""
    prod_user = str(paths["lakehouse"]["gold"]["als_user_factors"])
    prod_item = str(paths["lakehouse"]["gold"]["als_item_factors"])
    prod_report = str(Path(paths["reports"]["tables_dir"]) / "recsys_als_eval.json")

    if not smoke_test:
        return {
            "silver_transactions": str(paths["lakehouse"]["silver"]["transactions"]),
            "silver_customers": str(paths["lakehouse"]["silver"]["customers"]),
            "gold_popularity_global": str(paths["lakehouse"]["gold"]["popularity_global"]),
            "gold_popularity_age": str(paths["lakehouse"]["gold"]["popularity_age"]),
            "gold_als_user_factors": prod_user,
            "gold_als_item_factors": prod_item,
            "baselines_report": str(Path(paths["reports"]["tables_dir"]) / "recsys_baselines_val.json"),
            "report_path": str(Path(output_override)) if output_override else prod_report,
        }

    smoke_base = str(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_user = f"{smoke_base}/gold/als_user_factors"
    smoke_item = f"{smoke_base}/gold/als_item_factors"
    smoke_report = (
        str(Path(output_override))
        if output_override
        else f"{smoke_base}/reports/recsys_als_eval_smoke.json"
    )

    if Path(smoke_user).resolve() == Path(prod_user).resolve():
        raise ValueError("Safety violation (A03): smoke ALS user factors cannot equal production path.")
    if Path(smoke_item).resolve() == Path(prod_item).resolve():
        raise ValueError("Safety violation (A03): smoke ALS item factors cannot equal production path.")
    if Path(smoke_report).resolve() == Path(prod_report).resolve():
        raise ValueError("Safety violation (A03): smoke ALS report cannot overwrite production report.")

    return {
        "silver_transactions": str(paths["lakehouse"]["silver"]["transactions"]),
        "silver_customers": str(paths["lakehouse"]["silver"]["customers"]),
        "gold_popularity_global": str(paths["lakehouse"]["gold"]["popularity_global"]),
        "gold_popularity_age": str(paths["lakehouse"]["gold"]["popularity_age"]),
        "gold_als_user_factors": smoke_user,
        "gold_als_item_factors": smoke_item,
        "baselines_report": str(Path(paths["reports"]["tables_dir"]) / "recsys_baselines_val.json"),
        "report_path": smoke_report,
    }


def compute_als_topk_batch(
    user_ids: Sequence[int] | np.ndarray,
    user_factors: np.ndarray,
    item_ids: Sequence[str] | np.ndarray,
    item_factors: np.ndarray,
    top_k: int = 100,
    batch_size: int = 2048,
    device: str = "cuda",
) -> tuple[dict[int, list[str]], dict[int, list[float]]]:
    """Compute Top-K ALS items and exact dot-product scores via batched GPU/CPU matmul."""
    n_users = len(user_ids)
    n_items = len(item_ids)
    if n_users == 0 or n_items == 0 or top_k <= 0:
        return {}, {}

    u_arr = np.asarray(user_factors, dtype=np.float32)
    v_arr = np.asarray(item_factors, dtype=np.float32)
    if u_arr.shape[0] != n_users or v_arr.shape[0] != n_items:
        raise ValueError("Factor row count mismatch with user_ids/item_ids.")

    norm_items = [normalize_article_id(str(aid)) for aid in item_ids]
    k_eff = min(int(top_k), n_items)
    top_items: dict[int, list[str]] = {}
    top_scores: dict[int, list[float]] = {}

    try:
        import torch

        use_cuda = device == "cuda" and torch.cuda.is_available()
        dev = torch.device("cuda" if use_cuda else "cpu")
        with torch.inference_mode():
            v_t = torch.as_tensor(v_arr, dtype=torch.float32, device=dev)
            for start in range(0, n_users, batch_size):
                end = min(start + batch_size, n_users)
                u_t = torch.as_tensor(u_arr[start:end], dtype=torch.float32, device=dev)
                scores = torch.matmul(u_t, v_t.T)
                vals, idxs = torch.topk(scores, k=k_eff, dim=1, largest=True, sorted=True)
                vals_np = vals.cpu().numpy()
                idxs_np = idxs.cpu().numpy()
                for r, uid in enumerate(user_ids[start:end]):
                    uid_int = int(uid)
                    top_items[uid_int] = [norm_items[int(j)] for j in idxs_np[r]]
                    top_scores[uid_int] = [float(s) for s in vals_np[r]]
        return top_items, top_scores
    except ImportError:
        for start in range(0, n_users, batch_size):
            end = min(start + batch_size, n_users)
            scores = u_arr[start:end] @ v_arr.T
            if k_eff < n_items:
                part_idx = np.argpartition(-scores, kth=k_eff - 1, axis=1)[:, :k_eff]
                part_vals = np.take_along_axis(scores, part_idx, axis=1)
                order = np.argsort(-part_vals, axis=1, kind="mergesort")
                idxs_np = np.take_along_axis(part_idx, order, axis=1)
                vals_np = np.take_along_axis(part_vals, order, axis=1)
            else:
                idxs_np = np.argsort(-scores, axis=1, kind="mergesort")
                vals_np = np.take_along_axis(scores, idxs_np, axis=1)
            for r, uid in enumerate(user_ids[start:end]):
                uid_int = int(uid)
                top_items[uid_int] = [norm_items[int(j)] for j in idxs_np[r]]
                top_scores[uid_int] = [float(s) for s in vals_np[r]]
        return top_items, top_scores


def train_als_factors_for_week(
    df_tx: Any,
    target_week: int,
    rank: int = 64,
    max_iter: int = 12,
    reg_param: float = 0.08,
    alpha: float = 20.0,
    lookback_weeks: int = 16,
    als_decay_lambda: float = 0.02,
    seed: int = 42,
    smoke_test: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Train Spark MLlib Implicit ALS for one `target_week` using strict zero-leakage history."""
    from pyspark.ml.recommendation import ALS
    from pyspark.sql import functions as F

    min_week = int(target_week) - (2 if smoke_test else int(lookback_weeks))
    df_hist = df_tx.filter((F.col("week_num") >= min_week) & (F.col("week_num") < int(target_week)))
    if smoke_test:
        df_hist = df_hist.limit(20000)
    max_t_dat = df_hist.agg(F.max("t_dat").alias("max_t_dat")).collect()[0]["max_t_dat"]
    if max_t_dat is None:
        raise RuntimeError(f"No historical transactions found for ALS target_week={target_week}.")

    validate_no_temporal_leakage(max_t_dat, target_week)

    week_start, _ = hm_week_num_to_date_range(target_week)
    cutoff_date = week_start - timedelta(days=1)
    cutoff_lit = F.lit(cutoff_date.isoformat()).cast("date")

    ratings = (
        df_hist.withColumn("article_int_id", F.col("article_id").cast("int"))
        .withColumn("delta_days", F.datediff(cutoff_lit, F.col("t_dat")).cast("double"))
        .withColumn("w_tx", F.exp(-F.lit(float(als_decay_lambda)) * F.col("delta_days")))
        .groupBy("customer_idx", "article_int_id")
        .agg(F.sum("w_tx").cast("float").alias("weight"))
        .cache()
    )
    n_pairs = int(ratings.count())

    als = ALS(
        userCol="customer_idx",
        itemCol="article_int_id",
        ratingCol="weight",
        implicitPrefs=True,
        rank=int(rank),
        maxIter=int(max_iter),
        regParam=float(reg_param),
        alpha=float(alpha),
        coldStartStrategy="drop",
        nonnegative=False,
        seed=int(seed),
        numUserBlocks=16,
        numItemBlocks=16,
    )
    t0 = time.perf_counter()
    model = als.fit(ratings)
    train_sec = round(time.perf_counter() - t0, 3)

    user_factors_df = model.userFactors.select(
        F.col("id").cast("int").alias("customer_idx"),
        F.col("features"),
        F.lit(int(target_week)).cast("smallint").alias("target_week"),
    )
    item_factors_df = model.itemFactors.select(
        F.lpad(F.col("id").cast("string"), 10, "0").alias("article_id"),
        F.col("id").cast("int").alias("article_int_id"),
        F.col("features"),
        F.lit(int(target_week)).cast("smallint").alias("target_week"),
    )

    ratings.unpersist()
    stats = {
        "target_week": int(target_week),
        "max_feature_date_verified": str(max_t_dat),
        "num_interaction_pairs": n_pairs,
        "train_elapsed_sec": train_sec,
    }
    return user_factors_df, item_factors_df, stats


def _write_delta_partition(spark: Any, df: Any, out_dir: str, target_week: int) -> None:
    from delta.tables import DeltaTable

    if DeltaTable.isDeltaTable(spark, out_dir):
        (
            df.write.format("delta")
            .mode("overwrite")
            .option("replaceWhere", f"target_week = {int(target_week)}")
            .save(out_dir)
        )
    else:
        (
            df.write.format("delta")
            .partitionBy("target_week")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .save(out_dir)
        )


def _evaluate_als_for_week(
    spark: Any,
    df_tx: Any,
    df_cust: Any,
    df_pop_global: Any,
    df_pop_age: Any,
    user_factors_df: Any,
    item_factors_df: Any,
    target_week: int,
    baselines_report: dict[str, Any] | None,
) -> dict[str, Any]:
    from pyspark.sql import functions as F

    w_start, w_end = hm_week_num_to_date_range(target_week)
    df_gt_w = df_tx.filter(F.col("week_num") == int(target_week)).select("customer_idx", "article_id").distinct()
    gt_pdf = df_gt_w.toPandas()
    if gt_pdf.empty:
        return {"num_eval_users": 0}

    ground_truth: dict[int, set[str]] = defaultdict(set)
    for uid, aid in zip(gt_pdf["customer_idx"], gt_pdf["article_id"]):
        ground_truth[int(uid)].add(normalize_article_id(str(aid)))
    eval_users = sorted(ground_truth.keys())

    df_eval_users = df_gt_w.select("customer_idx").distinct()
    user_age_pdf = df_eval_users.join(
        df_cust.select("customer_idx", "age_bucket"), on="customer_idx", how="left"
    ).toPandas()
    user_age_buckets = {
        int(uid): str(b or "") for uid, b in zip(user_age_pdf["customer_idx"], user_age_pdf["age_bucket"])
    }

    pop_g_pdf = (
        df_pop_global.filter(F.col("target_week") == int(target_week))
        .orderBy(F.col("rank").asc())
        .select("article_id")
        .toPandas()
    )
    global_pop = [normalize_article_id(str(x)) for x in pop_g_pdf["article_id"].tolist()]

    pop_a_pdf = (
        df_pop_age.filter(F.col("target_week") == int(target_week))
        .orderBy(F.col("age_bucket").asc(), F.col("rank").asc())
        .select("age_bucket", "article_id")
        .toPandas()
    )
    age_pop_map: dict[str, list[str]] = defaultdict(list)
    for b, aid in zip(pop_a_pdf["age_bucket"], pop_a_pdf["article_id"]):
        age_pop_map[str(b)].append(normalize_article_id(str(aid)))

    uf_eval_pdf = user_factors_df.join(df_eval_users, on="customer_idx", how="inner").toPandas()
    if_pdf = item_factors_df.select("article_id", "features").toPandas()

    t_topk0 = time.perf_counter()
    if not uf_eval_pdf.empty and not if_pdf.empty:
        u_ids = uf_eval_pdf["customer_idx"].to_numpy(dtype=np.int64)
        u_mat = np.asarray(uf_eval_pdf["features"].tolist(), dtype=np.float32)
        i_ids = if_pdf["article_id"].astype(str).tolist()
        i_mat = np.asarray(if_pdf["features"].tolist(), dtype=np.float32)
        als_pure_preds, _ = compute_als_topk_batch(
            user_ids=u_ids,
            user_factors=u_mat,
            item_ids=i_ids,
            item_factors=i_mat,
            top_k=100,
            batch_size=2048,
            device="cuda",
        )
    else:
        als_pure_preds = {}
    topk_sec = round(time.perf_counter() - t_topk0, 3)

    als_fallback_preds: dict[int, list[str]] = {}
    covered_users = 0
    for uid in eval_users:
        pure_list = als_pure_preds.get(uid, [])
        if pure_list:
            covered_users += 1
        bucket = user_age_buckets.get(uid, "")
        age_list = age_pop_map.get(bucket, [])
        fb_list = fill_candidates_with_fallback(age_list, global_pop, max_candidates=100)
        als_fallback_preds[uid] = fill_candidates_with_fallback(pure_list, fb_list, max_candidates=100)
        if uid not in als_pure_preds:
            als_pure_preds[uid] = []

    def _metrics(preds: dict[int, list[str]]) -> dict[str, float]:
        m12 = map_at_k(ground_truth, preds, k=12)
        r12 = sum(recall_at_k(ground_truth[u], preds.get(u, []), k=12) for u in eval_users) / len(eval_users)
        cr100 = candidate_recall_at_k(ground_truth, preds, k=100)
        return {
            "map_at_12": round(float(m12), 6),
            "recall_at_12": round(float(r12), 6),
            "candidate_recall_at_100": round(float(cr100), 6),
        }

    m_pure = _metrics(als_pure_preds)
    m_fb = _metrics(als_fallback_preds)

    deltas: dict[str, Any] = {}
    if baselines_report and str(target_week) in baselines_report.get("weeks", {}):
        b_week = baselines_report["weeks"][str(target_week)]["baselines"]
        for ref_name in ("L0_age_pop", "L1_hybrid_heuristic"):
            if ref_name in b_week:
                deltas[f"vs_{ref_name}"] = {
                    "delta_map_at_12": round(m_fb["map_at_12"] - float(b_week[ref_name]["map_at_12"]), 6),
                    "delta_candidate_recall_at_100": round(
                        m_fb["candidate_recall_at_100"] - float(b_week[ref_name]["candidate_recall_at_100"]),
                        6,
                    ),
                }

    return {
        "split_role": "dev_model_selection" if target_week == 103 else "final_test_holdout",
        "week_date_range": [w_start.isoformat(), w_end.isoformat()],
        "num_eval_users": len(eval_users),
        "covered_eval_users": covered_users,
        "user_coverage_ratio": round(covered_users / float(len(eval_users)), 6),
        "gpu_topk_elapsed_sec": topk_sec,
        "L2_als_pure": m_pure,
        "L2_als_with_age_pop_fallback": m_fb,
        "deltas": deltas,
    }


def run_b5_als_pipeline(
    target_weeks: list[int] | None = None,
    lookback_weeks: int | None = None,
    als_decay_lambda: float = 0.02,
    smoke_test: bool = False,
    output_override: str | None = None,
    spark: Any = None,
) -> dict[str, Any]:
    """Run Spark MLlib Implicit ALS training (5 weeks) and evaluate L2 on Dev 103 / Test 104."""
    t_start = time.perf_counter()
    paths = get_paths_config()
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    als_cfg = model_cfg["recsys"]["als"]
    if smoke_test:
        weeks = target_weeks or [103]
        rank = 16
        max_iter = 4
    else:
        weeks = target_weeks or [100, 101, 102, 103, 104]
        rank = int(als_cfg["rank"])
        max_iter = int(als_cfg["max_iter"])

    lb_weeks = int(lookback_weeks or als_cfg["lookback_weeks"])
    reg_param = float(als_cfg["reg_param"])
    alpha = float(als_cfg["alpha"])

    io_paths = resolve_als_io_paths(paths, smoke_test=smoke_test, output_override=output_override)
    baselines_path = Path(io_paths["baselines_report"])
    baselines_report = (
        json.loads(baselines_path.read_text(encoding="utf-8")) if baselines_path.exists() else None
    )

    own_spark = spark is None
    if own_spark:
        spark = build_spark_session("B5_Implicit_ALS")

    try:
        df_tx = spark.read.format("delta").load(io_paths["silver_transactions"])
        df_cust = spark.read.format("delta").load(io_paths["silver_customers"])
        df_pop_global = spark.read.format("delta").load(io_paths["gold_popularity_global"])
        df_pop_age = spark.read.format("delta").load(io_paths["gold_popularity_age"])

        train_stats: dict[str, Any] = {}
        eval_weeks: dict[str, Any] = {}

        for w in weeks:
            print(f"[B5-ALS] Training Implicit ALS (rank={rank}, max_iter={max_iter}) for target_week={w}...")
            u_df, i_df, w_stat = train_als_factors_for_week(
                df_tx=df_tx,
                target_week=w,
                rank=rank,
                max_iter=max_iter,
                reg_param=reg_param,
                alpha=alpha,
                lookback_weeks=lb_weeks,
                als_decay_lambda=als_decay_lambda,
                seed=seed,
                smoke_test=smoke_test,
            )
            u_df = u_df.cache()
            i_df = i_df.cache()
            w_stat["num_users_with_factors"] = int(u_df.count())
            w_stat["num_items_with_factors"] = int(i_df.count())

            _write_delta_partition(spark, u_df, io_paths["gold_als_user_factors"], w)
            _write_delta_partition(spark, i_df, io_paths["gold_als_item_factors"], w)
            train_stats[str(w)] = w_stat

            if w in (103, 104):
                print(f"[B5-ALS] Evaluating L2 ALS on target_week={w} via GPU Top-K...")
                eval_weeks[str(w)] = _evaluate_als_for_week(
                    spark=spark,
                    df_tx=df_tx,
                    df_cust=df_cust,
                    df_pop_global=df_pop_global,
                    df_pop_age=df_pop_age,
                    user_factors_df=u_df,
                    item_factors_df=i_df,
                    target_week=w,
                    baselines_report=baselines_report,
                )

            u_df.unpersist()
            i_df.unpersist()

        report = {
            "seed": seed,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "smoke" if smoke_test else "full",
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
            "target_weeks": weeks,
            "als_config": {
                "lookback_weeks": lb_weeks,
                "rank": rank,
                "max_iter": max_iter,
                "reg_param": reg_param,
                "alpha": alpha,
                "als_decay_lambda": als_decay_lambda,
            },
            "training_per_week": train_stats,
            "evaluation": eval_weeks,
        }
        out_p = Path(io_paths["report_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[B5-ALS] Saved ALS evaluation report to {out_p}")
        return report
    finally:
        if own_spark:
            spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Spark MLlib Implicit ALS and evaluate L2.")
    parser.add_argument("--target-weeks", nargs="+", type=int, default=None)
    parser.add_argument("--lookback-weeks", type=int, default=None)
    parser.add_argument("--als-decay-lambda", type=float, default=0.02)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    run_b5_als_pipeline(
        target_weeks=args.target_weeks,
        lookback_weeks=args.lookback_weeks,
        als_decay_lambda=args.als_decay_lambda,
        smoke_test=args.smoke_test,
        output_override=args.output,
    )


if __name__ == "__main__":
    main()
