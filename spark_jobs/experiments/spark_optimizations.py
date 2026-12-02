"""TASK-BD-04 (WP-5 Batch 5A): 4 Quantitative Apache Spark Optimization Experiments & 2 Publication Figures.

Experiments:
1. Exp 1 (`exp1_aqe`): Adaptive Query Execution (AQE ON vs OFF, shuffle_partitions=200).
2. Exp 2 (`exp2_join_strategy`): Broadcast Hash Join vs Sort-Merge Join (with Physical Plan verification).
3. Exp 3 (`exp3_skew_basket_cap`): Data Skew & Daily Basket Cap Handling (Uncapped vs Cap <= 30).
4. Exp 4 (`exp4_storage_zorder`): Medallion Storage Summary + Isolated Point-Lookup & Delta Z-Ordering.

Figures (DPI=200):
- `reports/figures/bigdata_eda_storage.png` (2-panel: Long-Tail Pareto + Medallion Compression).
- `reports/figures/bigdata_spark_optimizations.png` (2x2 grid: Exp 1..4 timings & speedups).
"""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time
from typing import Any, Mapping, Sequence

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session
from src.utils.config import get_model_config, get_paths_config
from src.utils.seed import seed_everything


def resolve_spark_opt_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> dict[str, Path]:
    """Resolve isolated input/output/temp paths for smoke vs production runs (Finding A03).

    Raises:
        ValueError: If `smoke_test=True` attempts to overwrite production report paths.
    """
    tables_dir = Path(paths["reports"]["tables_dir"])
    figures_dir = Path(paths["reports"]["figures_dir"])
    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))

    prod_output = tables_dir / "spark_optimization_experiments.json"
    prod_fig_eda = figures_dir / "bigdata_eda_storage.png"
    prod_fig_opt = figures_dir / "bigdata_spark_optimizations.png"

    silver_tx = Path(paths["lakehouse"]["silver"]["transactions"])
    silver_art = Path(paths["lakehouse"]["silver"]["articles"])
    eda_json = tables_dir / "eda_summary.json"
    storage_json = tables_dir / "storage_benchmark.json"

    if not smoke_test:
        out_json = Path(output_override) if output_override else prod_output
        return {
            "silver_transactions": silver_tx,
            "silver_articles": silver_art,
            "eda_summary_json": eda_json,
            "storage_benchmark_json": storage_json,
            "output_json": out_json,
            "fig_eda_storage": prod_fig_eda,
            "fig_spark_opt": prod_fig_opt,
            "exp4_tmp_dir": smoke_base / "exp4_storage_bench",
        }

    smoke_out_default = smoke_base / "reports" / "spark_optimization_experiments_smoke.json"
    out_json = Path(output_override) if output_override else smoke_out_default

    resolved_out = out_json.resolve()
    if resolved_out == prod_output.resolve() or resolved_out.parent == tables_dir.resolve():
        raise ValueError(
            f"Safety violation (A03): smoke run cannot write to production report path '{out_json}'."
        )

    smoke_tx = smoke_base / "silver" / "transactions"
    smoke_art = smoke_base / "silver" / "articles"
    use_tx = smoke_tx if smoke_tx.exists() else silver_tx
    use_art = smoke_art if smoke_art.exists() else silver_art

    return {
        "silver_transactions": use_tx,
        "silver_articles": use_art,
        "eda_summary_json": eda_json,
        "storage_benchmark_json": storage_json,
        "output_json": out_json,
        "fig_eda_storage": smoke_base / "figures" / "bigdata_eda_storage.png",
        "fig_spark_opt": smoke_base / "figures" / "bigdata_spark_optimizations.png",
        "exp4_tmp_dir": smoke_base / "exp4_storage_bench_smoke",
    }


def get_system_ram_gb() -> tuple[float, float]:
    """Return `(total_ram_gb, available_ram_gb)` across Windows, Linux, and macOS."""
    try:
        if sys.platform == "win32":
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    round(stat.ullTotalPhys / (1024**3), 2),
                    round(stat.ullAvailPhys / (1024**3), 2),
                )
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_gb = round((pages * page_size) / (1024**3), 2)
            avail_gb = total_gb
            if hasattr(os, "sysconf_names") and "SC_AVPHYS_PAGES" in os.sysconf_names:
                avail_gb = round((os.sysconf("SC_AVPHYS_PAGES") * page_size) / (1024**3), 2)
            return total_gb, avail_gb
    except Exception:
        pass
    return 0.0, 0.0


def collect_hardware_metadata(spark: Any, driver_memory: str) -> dict[str, Any]:
    """Collect real runtime hardware & Spark environment metadata."""
    total_gb, avail_gb = get_system_ram_gb()
    return {
        "cpu_count": int(os.cpu_count() or 0),
        "ram_total_gb": total_gb,
        "ram_available_gb": avail_gb,
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "spark_version": str(getattr(spark, "version", "unknown")),
        "driver_memory": str(driver_memory),
    }


def compute_skew_pair_statistics_from_histogram(
    size_histogram: Mapping[int, int],
    cap: int = 30,
) -> dict[str, Any]:
    """Compute exact daily-basket skew & combinatorial pair explosion statistics from a histogram.

    Args:
        size_histogram: Mapping `{basket_size: num_baskets}` with `basket_size >= 1`.
        cap: Maximum basket size threshold (default `30`, matching `b4_cooccurrence.py`).
    """
    clean_hist: dict[int, int] = {}
    for k, cnt in size_histogram.items():
        ik = int(k)
        ic = int(cnt)
        if ik > 0 and ic > 0:
            clean_hist[ik] = clean_hist.get(ik, 0) + ic

    total_baskets = sum(clean_hist.values())
    if total_baskets == 0:
        return {
            "total_baskets": 0,
            "baskets_ge_2": 0,
            "baskets_gt_30": 0,
            "cap_threshold": int(cap),
            "max_basket_size": 0,
            "p99_basket_size": 0,
            "theoretical_pairs_uncapped": 0,
            "theoretical_pairs_capped_30": 0,
            "theoretical_pair_reduction_pct": 0.0,
        }

    sorted_sizes = sorted(clean_hist.keys())
    max_basket = sorted_sizes[-1]

    # Exact p99 via cumulative count (nearest-rank method)
    target_rank = math.ceil(0.99 * total_baskets)
    cum = 0
    p99_size = max_basket
    for sz in sorted_sizes:
        cum += clean_hist[sz]
        if cum >= target_rank:
            p99_size = sz
            break

    baskets_ge_2 = sum(cnt for sz, cnt in clean_hist.items() if sz >= 2)
    baskets_gt_cap = sum(cnt for sz, cnt in clean_hist.items() if sz > cap)

    pairs_uncapped = sum(cnt * (sz * (sz - 1) // 2) for sz, cnt in clean_hist.items() if sz >= 2)
    pairs_capped = sum(
        cnt * (sz * (sz - 1) // 2) for sz, cnt in clean_hist.items() if 2 <= sz <= cap
    )
    reduction_pct = (
        round((1.0 - (pairs_capped / pairs_uncapped)) * 100.0, 4) if pairs_uncapped > 0 else 0.0
    )

    return {
        "total_baskets": int(total_baskets),
        "baskets_ge_2": int(baskets_ge_2),
        "baskets_gt_30": int(baskets_gt_cap),
        "cap_threshold": int(cap),
        "max_basket_size": int(max_basket),
        "p99_basket_size": int(p99_size),
        "theoretical_pairs_uncapped": int(pairs_uncapped),
        "theoretical_pairs_capped_30": int(pairs_capped),
        "theoretical_pair_reduction_pct": float(reduction_pct),
    }


def compute_skew_pair_statistics(
    basket_sizes: Sequence[int],
    cap: int = 30,
) -> dict[str, Any]:
    """Compute skew statistics directly from a sequence of basket sizes (unit-test friendly)."""
    hist = Counter(int(s) for s in basket_sizes if int(s) > 0)
    return compute_skew_pair_statistics_from_histogram(hist, cap=cap)


def _dir_size_and_parquet_count(path: Path) -> tuple[float, int]:
    """Return `(total_size_mb, parquet_file_count)` excluding Delta `_delta_log` metadata."""
    total_bytes = 0
    parquet_files = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d != "_delta_log"]
        for fname in files:
            fpath = Path(root) / fname
            if fname.endswith(".parquet"):
                parquet_files += 1
                total_bytes += fpath.stat().st_size
    return round(total_bytes / (1024 * 1024), 4), int(parquet_files)


def _restore_spark_conf(spark: Any, prev_conf: dict[str, str | None]) -> None:
    for k, v in prev_conf.items():
        if v is None:
            try:
                spark.conf.unset(k)
            except Exception:
                pass
        else:
            spark.conf.set(k, v)


def _snapshot_spark_conf(spark: Any, keys: Sequence[str]) -> dict[str, str | None]:
    snap: dict[str, str | None] = {}
    for k in keys:
        try:
            snap[k] = spark.conf.get(k)
        except Exception:
            snap[k] = None
    return snap


def run_exp1_aqe(
    spark: Any,
    df_tx: Any,
    df_art: Any,
    shuffle_partitions: int = 200,
    num_runs: int = 2,
) -> dict[str, Any]:
    """Exp 1: Adaptive Query Execution (AQE OFF vs AQE ON with coalescePartitions)."""
    from pyspark.sql import functions as F

    conf_keys = [
        "spark.sql.shuffle.partitions",
        "spark.sql.adaptive.enabled",
        "spark.sql.adaptive.coalescePartitions.enabled",
        "spark.sql.adaptive.skewJoin.enabled",
        "spark.sql.autoBroadcastJoinThreshold",
    ]
    prev_conf = _snapshot_spark_conf(spark, conf_keys)

    def _build_query() -> Any:
        art_sel = df_art.select("article_id", "detector_class", "product_group_name")
        agg1 = df_tx.groupBy("article_id", "sales_channel_id").agg(
            F.count(F.lit(1)).alias("tx_cnt"),
            F.sum("price").alias("sum_price"),
            F.avg("price").alias("avg_price"),
        )
        return (
            agg1.join(art_sel, on="article_id", how="inner")
            .groupBy("detector_class", "product_group_name")
            .agg(
                F.sum("tx_cnt").alias("total_tx"),
                F.sum("sum_price").alias("total_revenue"),
            )
        )

    def _measure_mode(aqe_enabled: bool) -> dict[str, Any]:
        spark.conf.set("spark.sql.shuffle.partitions", str(shuffle_partitions))
        spark.conf.set("spark.sql.adaptive.enabled", "true" if aqe_enabled else "false")
        spark.conf.set(
            "spark.sql.adaptive.coalescePartitions.enabled",
            "true" if aqe_enabled else "false",
        )
        spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true" if aqe_enabled else "false")
        # Force shuffle on join too so AQE coalesce is clearly exercised
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "10485760")

        # 1 warm-up pass
        _ = _build_query().collect()

        runs_sec: list[float] = []
        last_rows: list[Any] = []
        for _ in range(max(1, num_runs)):
            q_df = _build_query()
            t0 = time.perf_counter()
            last_rows = q_df.collect()
            runs_sec.append(round(time.perf_counter() - t0, 4))

        # Measure actual post-shuffle partitions on the executed plan
        part_df = _build_query()
        post_parts = int(part_df.rdd.getNumPartitions())
        total_tx = int(sum(int(r["total_tx"] or 0) for r in last_rows))
        mean_sec = round(sum(runs_sec) / len(runs_sec), 4)

        return {
            "aqe_enabled": aqe_enabled,
            "configured_shuffle_partitions": int(shuffle_partitions),
            "num_runs": int(len(runs_sec)),
            "runs_sec": runs_sec,
            "elapsed_sec": mean_sec,
            "post_shuffle_partitions": post_parts,
            "result_rows": int(len(last_rows)),
            "total_tx_checksum": total_tx,
        }

    try:
        off_res = _measure_mode(aqe_enabled=False)
        on_res = _measure_mode(aqe_enabled=True)
    finally:
        _restore_spark_conf(spark, prev_conf)

    results_match = (
        off_res["result_rows"] == on_res["result_rows"]
        and off_res["total_tx_checksum"] == on_res["total_tx_checksum"]
    )
    if not results_match:
        raise RuntimeError(
            f"Exp 1 correctness mismatch: AQE OFF={off_res['result_rows']}/{off_res['total_tx_checksum']} "
            f"vs AQE ON={on_res['result_rows']}/{on_res['total_tx_checksum']}"
        )

    speedup = round(off_res["elapsed_sec"] / max(on_res["elapsed_sec"], 1e-6), 4)
    return {
        "shuffle_partitions": int(shuffle_partitions),
        "aqe_off": off_res,
        "aqe_on": on_res,
        "results_match": True,
        "partition_reduction_ratio": round(
            off_res["post_shuffle_partitions"] / max(on_res["post_shuffle_partitions"], 1), 2
        ),
        "speedup_x": speedup,
    }


def run_exp2_join_strategy(
    spark: Any,
    df_tx: Any,
    df_art: Any,
    num_runs: int = 2,
) -> dict[str, Any]:
    """Exp 2: Sort-Merge Join vs Broadcast Hash Join with executed Physical Plan verification."""
    from pyspark.sql import functions as F

    conf_keys = [
        "spark.sql.autoBroadcastJoinThreshold",
        "spark.sql.adaptive.enabled",
        "spark.sql.shuffle.partitions",
    ]
    prev_conf = _snapshot_spark_conf(spark, conf_keys)

    def _measure_join(use_broadcast: bool) -> dict[str, Any]:
        art_sel = df_art.select("article_id", "detector_class")
        if use_broadcast:
            spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "52428800")
            spark.conf.set("spark.sql.adaptive.enabled", "true")
            join_rhs = F.broadcast(art_sel)
            expected_op = "BroadcastHashJoin"
        else:
            spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
            # Disable AQE dynamic broadcast conversion so physical plan stays strictly SortMergeJoin
            spark.conf.set("spark.sql.adaptive.enabled", "false")
            join_rhs = art_sel
            expected_op = "SortMergeJoin"

        def _build() -> Any:
            return (
                df_tx.join(join_rhs, on="article_id", how="inner")
                .groupBy("detector_class")
                .agg(
                    F.count(F.lit(1)).alias("tx_cnt"),
                    F.sum("price").alias("total_revenue"),
                )
            )

        # Warm-up
        _ = _build().collect()

        runs_sec: list[float] = []
        last_rows: list[Any] = []
        plan_str = ""
        for _ in range(max(1, num_runs)):
            q_df = _build()
            t0 = time.perf_counter()
            last_rows = q_df.collect()
            runs_sec.append(round(time.perf_counter() - t0, 4))
            plan_str = str(q_df._jdf.queryExecution().executedPlan().toString())

        verified = expected_op in plan_str
        total_tx = int(sum(int(r["tx_cnt"] or 0) for r in last_rows))
        mean_sec = round(sum(runs_sec) / len(runs_sec), 4)

        return {
            "expected_operator": expected_op,
            "verified_plan_operator": expected_op if verified else "UNVERIFIED",
            "plan_verified": bool(verified),
            "num_runs": int(len(runs_sec)),
            "runs_sec": runs_sec,
            "elapsed_sec": mean_sec,
            "result_rows": int(len(last_rows)),
            "total_tx_checksum": total_tx,
        }

    try:
        smj_res = _measure_join(use_broadcast=False)
        bhj_res = _measure_join(use_broadcast=True)
    finally:
        _restore_spark_conf(spark, prev_conf)

    results_match = (
        smj_res["result_rows"] == bhj_res["result_rows"]
        and smj_res["total_tx_checksum"] == bhj_res["total_tx_checksum"]
    )
    if not results_match:
        raise RuntimeError(
            f"Exp 2 correctness mismatch: SMJ={smj_res['result_rows']}/{smj_res['total_tx_checksum']} "
            f"vs BHJ={bhj_res['result_rows']}/{bhj_res['total_tx_checksum']}"
        )

    speedup = round(smj_res["elapsed_sec"] / max(bhj_res["elapsed_sec"], 1e-6), 4)
    return {
        "sort_merge_join": smj_res,
        "broadcast_hash_join": bhj_res,
        "results_match": True,
        "speedup_x": speedup,
    }


def run_exp3_skew_basket_cap(
    spark: Any,
    df_tx: Any,
    max_basket_size: int = 30,
    window_weeks: int = 16,
    smoke_test: bool = False,
    total_ram_gb: float = 24.0,
) -> dict[str, Any]:
    """Exp 3: Data Skew & Daily Basket Cap Handling (Uncapped vs Cap <= 30)."""
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window

    # Determine week window cleanly
    wk_bounds = df_tx.agg(
        F.min("week_num").alias("min_w"), F.max("week_num").alias("max_w")
    ).collect()[0]
    if wk_bounds["max_w"] is None:
        raise ValueError("Input transactions DataFrame is empty for Exp 3.")

    # Use weeks 87..102 (16w lookback before Dev 103) when available; adapt cleanly for subset/smoke
    wk_min = int(wk_bounds["min_w"])
    wk_max = int(wk_bounds["max_w"])
    eff_weeks = 2 if smoke_test else int(window_weeks)
    max_w = 102 if (wk_min <= 102 <= wk_max) else wk_max
    min_w = max(wk_min, max_w - eff_weeks + 1)

    def _compute_baskets(w_lo: int, w_hi: int) -> tuple[Any, dict[str, Any]]:
        df_slice = df_tx.filter((F.col("week_num") >= w_lo) & (F.col("week_num") <= w_hi))
        baskets_raw = df_slice.select("customer_idx", "t_dat", "article_id").distinct()
        w_basket = Window.partitionBy("customer_idx", "t_dat")
        baskets_sized = baskets_raw.withColumn("basket_size", F.count("article_id").over(w_basket))

        hist_rows = (
            baskets_sized.select("customer_idx", "t_dat", "basket_size")
            .distinct()
            .groupBy("basket_size")
            .agg(F.count(F.lit(1)).alias("num_baskets"))
            .collect()
        )
        hist_map = {int(r["basket_size"]): int(r["num_baskets"]) for r in hist_rows}
        skew_stats = compute_skew_pair_statistics_from_histogram(hist_map, cap=max_basket_size)
        return baskets_sized, skew_stats

    baskets_sized, skew_stats = _compute_baskets(min_w, max_w)

    # Hardware safety check per brief Section 4.2 Exp 3:
    # On <= 16GB RAM machines, if max_basket_size > 200 in 16-week slice, narrow to 8 weeks to avoid OOM
    narrowed_for_ram = False
    if (
        not smoke_test
        and total_ram_gb > 0
        and total_ram_gb <= 16.5
        and skew_stats["max_basket_size"] > 200
        and eff_weeks > 8
    ):
        eff_weeks = 8
        min_w = max(int(wk_bounds["min_w"]), max_w - eff_weeks + 1)
        baskets_sized, skew_stats = _compute_baskets(min_w, max_w)
        narrowed_for_ram = True

    baskets_sized = baskets_sized.cache()
    _ = baskets_sized.count()  # Materialize cache before timing self-joins

    def _run_pair_join(apply_cap: bool) -> dict[str, Any]:
        if apply_cap:
            filtered = baskets_sized.filter(
                (F.col("basket_size") >= 2) & (F.col("basket_size") <= max_basket_size)
            ).select("customer_idx", "t_dat", "article_id")
        else:
            filtered = baskets_sized.filter(F.col("basket_size") >= 2).select(
                "customer_idx", "t_dat", "article_id"
            )

        a = filtered.alias("a")
        b = filtered.alias("b")
        pairs_df = (
            a.join(
                b,
                (F.col("a.customer_idx") == F.col("b.customer_idx"))
                & (F.col("a.t_dat") == F.col("b.t_dat"))
                & (F.col("a.article_id") < F.col("b.article_id")),
                how="inner",
            )
            .groupBy(
                F.col("a.article_id").alias("article_id"),
                F.col("b.article_id").alias("co_article_id"),
            )
            .agg(F.count(F.lit(1)).alias("pair_cnt"))
        )

        t0 = time.perf_counter()
        summary_row = pairs_df.agg(
            F.count(F.lit(1)).alias("distinct_pair_rows"),
            F.sum("pair_cnt").alias("total_pair_instances"),
        ).collect()[0]
        elapsed = round(time.perf_counter() - t0, 4)

        return {
            "elapsed_sec": elapsed,
            "distinct_pair_rows": int(summary_row["distinct_pair_rows"] or 0),
            "total_pair_instances": int(summary_row["total_pair_instances"] or 0),
        }

    try:
        uncapped_res = _run_pair_join(apply_cap=False)
        capped_res = _run_pair_join(apply_cap=True)
    finally:
        baskets_sized.unpersist()

    uncapped_inst = uncapped_res["total_pair_instances"]
    capped_inst = capped_res["total_pair_instances"]
    pair_reduction_pct = (
        round((1.0 - (capped_inst / uncapped_inst)) * 100.0, 4) if uncapped_inst > 0 else 0.0
    )
    speedup = round(uncapped_res["elapsed_sec"] / max(capped_res["elapsed_sec"], 1e-6), 4)

    return {
        "window_weeks": int(max_w - min_w + 1),
        "week_range": [int(min_w), int(max_w)],
        "narrowed_for_low_ram": narrowed_for_ram,
        "skew_statistics": skew_stats,
        "uncapped": uncapped_res,
        "capped_30": capped_res,
        "pair_reduction_pct": pair_reduction_pct,
        "speedup_x": speedup,
    }


def run_exp4_storage_zorder(
    spark: Any,
    df_tx: Any,
    storage_benchmark_path: Path,
    tmp_dir: Path,
    seed: int = 42,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Exp 4: Medallion Storage Compression Summary + Isolated Point-Lookup & Delta Z-Ordering."""
    from delta.tables import DeltaTable
    from pyspark.sql import functions as F

    medallion_summary: dict[str, Any] = {}
    if storage_benchmark_path.exists():
        sb = json.loads(storage_benchmark_path.read_text(encoding="utf-8"))
        medallion_summary = {
            "source_report": str(storage_benchmark_path).replace("\\", "/"),
            "total_raw_csv_mb": sb["summary"]["total_raw_csv_mb"],
            "total_delta_bronze_mb": sb["summary"]["total_delta_bronze_mb"],
            "total_delta_silver_mb": sb["summary"]["total_delta_silver_mb"],
            "ratio_csv_to_bronze": sb["summary"]["compression_ratios"]["raw_csv_to_delta_bronze"],
            "ratio_csv_to_silver": sb["summary"]["compression_ratios"]["raw_csv_to_delta_silver"],
            "transactions_raw_mb": sb["raw_csv_tables"]["transactions"]["size_mb"],
            "transactions_silver_mb": sb["delta_silver_tables"]["transactions"]["size_mb"],
            "transactions_compression_ratio": round(
                sb["raw_csv_tables"]["transactions"]["size_mb"]
                / max(sb["delta_silver_tables"]["transactions"]["size_mb"], 1e-6),
                2,
            ),
        }

    # Build isolated slice (4 weeks 101..104 in full, ~5K rows in smoke)
    if smoke_test:
        df_slice = df_tx.limit(5000).cache()
    else:
        df_slice = df_tx.filter((F.col("week_num") >= 101) & (F.col("week_num") <= 104)).cache()

    slice_rows = int(df_slice.count())
    if slice_rows == 0:
        df_slice.unpersist()
        raise ValueError("Exp 4 transaction slice is empty.")

    # Pick 5 deterministic real customer_idx and 5 real article_id
    rng = random.Random(seed)
    cust_pool = [
        int(r["customer_idx"])
        for r in df_slice.select("customer_idx").distinct().orderBy("customer_idx").limit(500).collect()
    ]
    art_pool = [
        str(r["article_id"])
        for r in df_slice.select("article_id").distinct().orderBy("article_id").limit(500).collect()
    ]
    sample_custs = rng.sample(cust_pool, min(5, len(cust_pool)))
    sample_arts = rng.sample(art_pool, min(5, len(art_pool)))

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    parquet_dir = tmp_dir / "plain_parquet"
    delta_raw_dir = tmp_dir / "delta_unoptimized"
    delta_z_dir = tmp_dir / "delta_zordered"

    try:
        # 1. Write 3 isolated formats
        t0 = time.perf_counter()
        df_slice.repartition(8).write.mode("overwrite").parquet(str(parquet_dir))
        write_parquet_sec = round(time.perf_counter() - t0, 4)

        t0 = time.perf_counter()
        df_slice.repartition(8).write.format("delta").mode("overwrite").save(str(delta_raw_dir))
        write_delta_sec = round(time.perf_counter() - t0, 4)

        t0 = time.perf_counter()
        df_slice.repartition(8).write.format("delta").mode("overwrite").save(str(delta_z_dir))
        dt = DeltaTable.forPath(spark, str(delta_z_dir))
        dt.optimize().executeZOrderBy("customer_idx", "article_id")
        # Retention duration check is disabled in spark_config.yaml; disable parallelDelete to avoid 10K local tasks
        spark.conf.set("spark.databricks.delta.vacuum.parallelDelete.enabled", "false")
        dt.vacuum(0)
        write_zorder_sec = round(time.perf_counter() - t0, 4)
        df_slice.unpersist()

        def _bench_format(fmt: str, path: Path, write_sec: float) -> dict[str, Any]:
            reader = (
                (lambda: spark.read.parquet(str(path)))
                if fmt == "parquet"
                else (lambda: spark.read.format("delta").load(str(path)))
            )
            # Warm-up 1 lookup
            _ = reader().filter(F.col("customer_idx") == sample_custs[0]).count()

            cust_latencies_ms: list[float] = []
            cust_counts: list[int] = []
            for cid in sample_custs:
                t_q = time.perf_counter()
                cnt = int(reader().filter(F.col("customer_idx") == cid).count())
                cust_latencies_ms.append(round((time.perf_counter() - t_q) * 1000.0, 2))
                cust_counts.append(cnt)

            art_latencies_ms: list[float] = []
            art_counts: list[int] = []
            for aid in sample_arts:
                t_q = time.perf_counter()
                cnt = int(reader().filter(F.col("article_id") == aid).count())
                art_latencies_ms.append(round((time.perf_counter() - t_q) * 1000.0, 2))
                art_counts.append(cnt)

            avg_cust_ms = round(sum(cust_latencies_ms) / max(len(cust_latencies_ms), 1), 2)
            avg_art_ms = round(sum(art_latencies_ms) / max(len(art_latencies_ms), 1), 2)
            all_ms = cust_latencies_ms + art_latencies_ms
            avg_total_ms = round(sum(all_ms) / max(len(all_ms), 1), 2)
            size_mb, n_files = _dir_size_and_parquet_count(path)

            return {
                "write_and_optimize_sec": write_sec,
                "disk_size_mb": size_mb,
                "parquet_file_count": n_files,
                "avg_customer_lookup_ms": avg_cust_ms,
                "avg_article_lookup_ms": avg_art_ms,
                "avg_point_lookup_ms": avg_total_ms,
                "avg_point_lookup_sec": round(avg_total_ms / 1000.0, 4),
                "customer_counts_checksum": cust_counts,
                "article_counts_checksum": art_counts,
            }

        res_parquet = _bench_format("parquet", parquet_dir, write_parquet_sec)
        res_delta_raw = _bench_format("delta", delta_raw_dir, write_delta_sec)
        res_delta_z = _bench_format("delta", delta_z_dir, write_zorder_sec)

        counts_match = (
            res_parquet["customer_counts_checksum"] == res_delta_raw["customer_counts_checksum"]
            == res_delta_z["customer_counts_checksum"]
            and res_parquet["article_counts_checksum"] == res_delta_raw["article_counts_checksum"]
            == res_delta_z["article_counts_checksum"]
        )
        if not counts_match:
            raise RuntimeError("Exp 4 point-lookup counts differ across storage formats.")

        speedup_vs_parquet = round(
            res_parquet["avg_point_lookup_ms"] / max(res_delta_z["avg_point_lookup_ms"], 1e-6), 4
        )
        speedup_vs_delta_raw = round(
            res_delta_raw["avg_point_lookup_ms"] / max(res_delta_z["avg_point_lookup_ms"], 1e-6), 4
        )

        return {
            "medallion_storage_summary": medallion_summary,
            "zorder_point_lookup_benchmark": {
                "slice_rows": slice_rows,
                "week_range": "smoke_sample" if smoke_test else [101, 104],
                "sample_customer_ids": sample_custs,
                "sample_article_ids": sample_arts,
                "plain_parquet": res_parquet,
                "delta_unoptimized": res_delta_raw,
                "delta_zordered": res_delta_z,
                "counts_match": True,
                "zorder_speedup_vs_parquet_x": speedup_vs_parquet,
                "zorder_speedup_vs_delta_unoptimized_x": speedup_vs_delta_raw,
            },
        }
    finally:
        # Always remove temporary benchmark directory so disk space is reclaimed
        shutil.rmtree(tmp_dir, ignore_errors=True)


def plot_bigdata_eda_storage(
    eda_summary: dict[str, Any],
    storage_benchmark: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Render 2-panel Big Data EDA Long-Tail & Medallion Storage Compression figure (DPI=200)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=200)
    fig.patch.set_facecolor("white")

    # --- Panel A: Long-Tail Pareto & Omnichannel ---
    lt = eda_summary["long_tail_analysis"]
    shares = lt["top_article_tx_share_pct"]
    gini_sold = float(lt.get("gini_sold_articles", 0.0))
    ch = eda_summary["dataset_overview"]["sales_channel_distribution"]
    online_pct = float(ch["online_2"]["pct"])
    store_pct = float(ch["store_1"]["pct"])

    x_labels = ["Top 1%", "Top 5%", "Top 10%", "Top 20%", "All (100%)"]
    x_pos = np.arange(len(x_labels))
    y_vals = [
        float(shares["top_1_pct_articles"]),
        float(shares["top_5_pct_articles"]),
        float(shares["top_10_pct_articles"]),
        float(shares["top_20_pct_articles"]),
        100.0,
    ]
    bar_colors = ["#1d4ed8", "#2563eb", "#3b82f6", "#60a5fa", "#cbd5e1"]
    bars = ax1.bar(x_pos, y_vals, width=0.56, color=bar_colors, edgecolor="#1e293b", linewidth=0.7)
    ax1.plot(x_pos, y_vals, color="#dc2626", marker="o", linewidth=2.0, markersize=6, label="Cumulative TX Share")

    for bar, val in zip(bars, y_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("Share of Total Transactions (%)")
    ax1.set_title("A. H&M Long-Tail Pareto Concentration (31.79M TX)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    callout_text = (
        f"Gini (Sold Items): {gini_sold:.4f}\n"
        f"Online (Ch. 2): {online_pct:.2f}%\n"
        f"Store  (Ch. 1): {store_pct:.2f}%"
    )
    ax1.text(
        0.03,
        0.95,
        callout_text,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#64748b", alpha=0.95),
    )

    # --- Panel B: Medallion Storage Compression ---
    raw_t = storage_benchmark["raw_csv_tables"]
    brz_t = storage_benchmark["delta_bronze_tables"]
    slv_t = storage_benchmark["delta_silver_tables"]
    summ = storage_benchmark["summary"]

    stages = ["Raw CSV\n(Source)", "Delta Bronze\n(Snappy)", "Delta Silver\n(Partitioned + Z-Order)"]
    tx_mb = [
        float(raw_t["transactions"]["size_mb"]),
        float(brz_t["transactions"]["size_mb"]),
        float(slv_t["transactions"]["size_mb"]),
    ]
    cust_mb = [
        float(raw_t["customers"]["size_mb"]),
        float(brz_t["customers"]["size_mb"]),
        float(slv_t["customers"]["size_mb"]) + float(slv_t.get("customer_mapping", {}).get("size_mb", 0.0)),
    ]
    art_mb = [
        float(raw_t["articles"]["size_mb"]),
        float(brz_t["articles"]["size_mb"]),
        float(slv_t["articles"]["size_mb"]),
    ]

    x2 = np.arange(len(stages))
    w2 = 0.50
    ax2.bar(x2, tx_mb, width=w2, label="transactions", color="#0f766e", edgecolor="#1e293b", linewidth=0.7)
    ax2.bar(
        x2,
        cust_mb,
        width=w2,
        bottom=tx_mb,
        label="customers (+ mapping)",
        color="#f59e0b",
        edgecolor="#1e293b",
        linewidth=0.7,
    )
    bottom_art = [t + c for t, c in zip(tx_mb, cust_mb)]
    ax2.bar(
        x2,
        art_mb,
        width=w2,
        bottom=bottom_art,
        label="articles",
        color="#6366f1",
        edgecolor="#1e293b",
        linewidth=0.7,
    )

    totals = [
        float(summ["total_raw_csv_mb"]),
        float(summ["total_delta_bronze_mb"]),
        float(summ["total_delta_silver_mb"]),
    ]
    ratios = [
        "1.00× (Base)",
        f"{float(summ['compression_ratios']['raw_csv_to_delta_bronze']):.2f}×",
        f"{float(summ['compression_ratios']['raw_csv_to_delta_silver']):.2f}×",
    ]
    for xi, tot, ratio_lbl in zip(x2, totals, ratios):
        ax2.text(
            xi,
            tot + max(totals) * 0.025,
            f"{tot:,.1f} MB\n({ratio_lbl})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages)
    ax2.set_ylim(0, max(totals) * 1.24)
    ax2.set_ylabel("Disk Footprint (MB)")
    ax2.set_title("B. Medallion Lakehouse Storage Compression")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(pad=2.0)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_bigdata_spark_optimizations(
    exp_results: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Render 2x2 grid comparing all 4 Apache Spark optimization experiments (DPI=200)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=200)
    fig.patch.set_facecolor("white")

    def _style_ax(ax: Any, title: str, ylabel: str) -> None:
        ax.set_title(title, pad=10)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # --- Panel 1: Exp 1 AQE ---
    ax = axes[0, 0]
    e1 = exp_results["exp1_aqe"]
    t_off = float(e1["aqe_off"]["elapsed_sec"])
    t_on = float(e1["aqe_on"]["elapsed_sec"])
    p_off = int(e1["aqe_off"]["post_shuffle_partitions"])
    p_on = int(e1["aqe_on"]["post_shuffle_partitions"])
    sp1 = float(e1["speedup_x"])

    bars1 = ax.bar(
        [f"AQE OFF\n({p_off} parts)", f"AQE ON\n({p_on} parts)"],
        [t_off, t_on],
        width=0.46,
        color=["#94a3b8", "#2563eb"],
        edgecolor="#1e293b",
        linewidth=0.8,
    )
    ymax1 = max(t_off, t_on, 0.01) * 1.28
    ax.set_ylim(0, ymax1)
    ax.text(bars1[0].get_x() + bars1[0].get_width() / 2, t_off + ymax1 * 0.03, f"{t_off:.2f}s\n(1.00×)", ha="center", va="bottom", fontweight="bold")
    ax.text(bars1[1].get_x() + bars1[1].get_width() / 2, t_on + ymax1 * 0.03, f"{t_on:.2f}s\n({sp1:.2f}×)", ha="center", va="bottom", fontweight="bold", color="#1d4ed8")
    _style_ax(ax, "Exp 1: Adaptive Query Execution (AQE Coalesce)", "Query Latency (s)")

    # --- Panel 2: Exp 2 Join Strategy ---
    ax = axes[0, 1]
    e2 = exp_results["exp2_join_strategy"]
    t_smj = float(e2["sort_merge_join"]["elapsed_sec"])
    t_bhj = float(e2["broadcast_hash_join"]["elapsed_sec"])
    sp2 = float(e2["speedup_x"])

    bars2 = ax.bar(
        ["Sort-Merge Join\n(Threshold = -1)", "Broadcast Hash Join\n(50 MB + hint)"],
        [t_smj, t_bhj],
        width=0.46,
        color=["#f97316", "#059669"],
        edgecolor="#1e293b",
        linewidth=0.8,
    )
    ymax2 = max(t_smj, t_bhj, 0.01) * 1.28
    ax.set_ylim(0, ymax2)
    ax.text(bars2[0].get_x() + bars2[0].get_width() / 2, t_smj + ymax2 * 0.03, f"{t_smj:.2f}s\n(1.00×)", ha="center", va="bottom", fontweight="bold")
    ax.text(bars2[1].get_x() + bars2[1].get_width() / 2, t_bhj + ymax2 * 0.03, f"{t_bhj:.2f}s\n({sp2:.2f}×)", ha="center", va="bottom", fontweight="bold", color="#047857")
    _style_ax(ax, "Exp 2: Broadcast Hash Join vs Sort-Merge Join", "Join + Agg Latency (s)")

    # --- Panel 3: Exp 3 Skew & Daily Basket Cap ---
    ax = axes[1, 0]
    e3 = exp_results["exp3_skew_basket_cap"]
    t_uncap = float(e3["uncapped"]["elapsed_sec"])
    t_cap = float(e3["capped_30"]["elapsed_sec"])
    sp3 = float(e3["speedup_x"])
    red_pct = float(e3["pair_reduction_pct"])
    max_b = int(e3["skew_statistics"]["max_basket_size"])

    bars3 = ax.bar(
        [f"Uncapped\n(max basket={max_b})", f"Capped <= 30\n(-{red_pct:.1f}% pairs)"],
        [t_uncap, t_cap],
        width=0.46,
        color=["#dc2626", "#0d9488"],
        edgecolor="#1e293b",
        linewidth=0.8,
    )
    ymax3 = max(t_uncap, t_cap, 0.01) * 1.28
    ax.set_ylim(0, ymax3)
    ax.text(bars3[0].get_x() + bars3[0].get_width() / 2, t_uncap + ymax3 * 0.03, f"{t_uncap:.2f}s\n(1.00×)", ha="center", va="bottom", fontweight="bold")
    ax.text(bars3[1].get_x() + bars3[1].get_width() / 2, t_cap + ymax3 * 0.03, f"{t_cap:.2f}s\n({sp3:.2f}×)", ha="center", va="bottom", fontweight="bold", color="#0f766e")
    _style_ax(ax, "Exp 3: Data Skew & Daily Basket Cap (O(k^2) Guard)", "Co-occurrence Self-Join Latency (s)")

    # --- Panel 4: Exp 4 Storage & Z-Order Point Lookup ---
    ax = axes[1, 1]
    e4 = exp_results["exp4_storage_zorder"]["zorder_point_lookup_benchmark"]
    t_pq = float(e4["plain_parquet"]["avg_point_lookup_sec"])
    t_du = float(e4["delta_unoptimized"]["avg_point_lookup_sec"])
    t_dz = float(e4["delta_zordered"]["avg_point_lookup_sec"])
    f_pq = int(e4["plain_parquet"]["parquet_file_count"])
    f_du = int(e4["delta_unoptimized"]["parquet_file_count"])
    f_dz = int(e4["delta_zordered"]["parquet_file_count"])
    sp4_pq = float(e4["zorder_speedup_vs_parquet_x"])

    x4 = np.arange(3)
    vals4 = [t_pq, t_du, t_dz]
    labels4 = [
        f"Plain Parquet\n({f_pq} files)",
        f"Delta Unopt.\n({f_du} files)",
        f"Delta Z-Order\n({f_dz} files)",
    ]
    bars4 = ax.bar(
        x4,
        vals4,
        width=0.50,
        color=["#64748b", "#f59e0b", "#7c3aed"],
        edgecolor="#1e293b",
        linewidth=0.8,
    )
    ymax4 = max(vals4 + [0.01]) * 1.30
    ax.set_ylim(0, ymax4)
    ax.set_xticks(x4)
    ax.set_xticklabels(labels4)
    rel_labels = [
        f"{t_pq:.3f}s\n(1.00×)",
        f"{t_du:.3f}s\n({(t_pq / max(t_du, 1e-6)):.2f}×)",
        f"{t_dz:.3f}s\n({sp4_pq:.2f}×)",
    ]
    for b, lbl, col in zip(bars4, rel_labels, ["#0f172a", "#92400e", "#6d28d9"]):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + ymax4 * 0.03,
            lbl,
            ha="center",
            va="bottom",
            fontweight="bold",
            color=col,
        )
    _style_ax(ax, "Exp 4: Point-Lookup Latency (Parquet vs Delta Z-Order)", "Avg Point-Lookup Latency (s)")

    run_mode = str(exp_results.get("run_mode", "full"))
    hw = exp_results.get("hardware", {})
    suptitle = (
        f"Apache Spark 3.5.3 + Delta Lake 3.2.1 Optimization Experiments "
        f"(mode={run_mode}, driver={hw.get('driver_memory', '?')}, RAM={hw.get('ram_total_gb', '?')} GB)"
    )
    fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96], pad=2.0)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def run_all_spark_optimizations(
    smoke_test: bool = False,
    driver_memory: str | None = None,
    max_weeks: int = 105,
    output_override: str | None = None,
    skip_figures: bool = False,
    spark: Any = None,
) -> dict[str, Any]:
    """Execute all 4 Spark optimization experiments, save JSON, and generate 2 figures."""
    from pyspark.sql import functions as F

    t_all = time.perf_counter()
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    paths = get_paths_config()
    io_paths = resolve_spark_opt_paths(
        paths=paths,
        smoke_test=smoke_test,
        output_override=output_override,
    )

    total_ram_gb, _ = get_system_ram_gb()
    eff_driver_mem = driver_memory
    if eff_driver_mem is None:
        if smoke_test:
            eff_driver_mem = "2g"
        elif total_ram_gb > 0 and total_ram_gb <= 16.5:
            eff_driver_mem = "4g"
        else:
            eff_driver_mem = "8g"

    own_spark = spark is None
    if own_spark:
        spark = build_spark_session(
            app_name="WP5_Spark_Optimizations",
            include_kafka=False,
            include_jdbc=False,
            driver_memory=eff_driver_mem,
        )

    try:
        df_tx_raw = spark.read.format("delta").load(str(io_paths["silver_transactions"]))
        df_art = spark.read.format("delta").load(str(io_paths["silver_articles"]))

        if smoke_test:
            df_tx = df_tx_raw.filter(F.col("week_num") >= 103).limit(5000).cache()
            run_mode = "smoke_test"
        elif max_weeks < 105:
            min_keep_week = max(0, 105 - int(max_weeks))
            df_tx = df_tx_raw.filter(F.col("week_num") >= min_keep_week)
            run_mode = "subset_low_ram"
        else:
            df_tx = df_tx_raw
            run_mode = "full"

        tx_rows_evaluated = int(df_tx.count())
        art_rows = int(df_art.count())
        hw_meta = collect_hardware_metadata(spark, eff_driver_mem)

        print(
            f"[WP5-5A] Starting 4 Spark optimization experiments "
            f"(mode={run_mode}, tx_rows={tx_rows_evaluated:,}, art_rows={art_rows:,}, driver={eff_driver_mem})"
        )

        num_runs = 1 if smoke_test else 2
        exp1 = run_exp1_aqe(spark, df_tx, df_art, shuffle_partitions=200, num_runs=num_runs)
        print(
            f"[WP5-5A][Exp1 AQE] OFF={exp1['aqe_off']['elapsed_sec']}s ({exp1['aqe_off']['post_shuffle_partitions']}p) "
            f"-> ON={exp1['aqe_on']['elapsed_sec']}s ({exp1['aqe_on']['post_shuffle_partitions']}p), "
            f"speedup={exp1['speedup_x']}x"
        )

        exp2 = run_exp2_join_strategy(spark, df_tx, df_art, num_runs=num_runs)
        print(
            f"[WP5-5A][Exp2 Join] SMJ={exp2['sort_merge_join']['elapsed_sec']}s ({exp2['sort_merge_join']['verified_plan_operator']}) "
            f"-> BHJ={exp2['broadcast_hash_join']['elapsed_sec']}s ({exp2['broadcast_hash_join']['verified_plan_operator']}), "
            f"speedup={exp2['speedup_x']}x"
        )

        exp3 = run_exp3_skew_basket_cap(
            spark,
            df_tx,
            max_basket_size=30,
            window_weeks=16,
            smoke_test=smoke_test,
            total_ram_gb=total_ram_gb,
        )
        print(
            f"[WP5-5A][Exp3 Skew] weeks={exp3['week_range']} uncapped={exp3['uncapped']['elapsed_sec']}s "
            f"-> cap30={exp3['capped_30']['elapsed_sec']}s, "
            f"pair_reduction={exp3['pair_reduction_pct']}%, speedup={exp3['speedup_x']}x"
        )

        exp4 = run_exp4_storage_zorder(
            spark=spark,
            df_tx=df_tx,
            storage_benchmark_path=io_paths["storage_benchmark_json"],
            tmp_dir=io_paths["exp4_tmp_dir"],
            seed=seed,
            smoke_test=smoke_test,
        )
        z_res = exp4["zorder_point_lookup_benchmark"]
        print(
            f"[WP5-5A][Exp4 Storage/Z-Order] parquet={z_res['plain_parquet']['avg_point_lookup_ms']}ms "
            f"| delta_raw={z_res['delta_unoptimized']['avg_point_lookup_ms']}ms "
            f"| delta_z={z_res['delta_zordered']['avg_point_lookup_ms']}ms "
            f"(speedup_vs_parquet={z_res['zorder_speedup_vs_parquet_x']}x)"
        )

        if smoke_test:
            df_tx.unpersist()

        payload: dict[str, Any] = {
            "report_id": "spark_optimization_experiments",
            "seed": seed,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_mode": run_mode,
            "max_weeks_param": int(max_weeks),
            "tx_rows_evaluated": tx_rows_evaluated,
            "articles_rows": art_rows,
            "total_elapsed_sec": round(time.perf_counter() - t_all, 3),
            "hardware": hw_meta,
            "exp1_aqe": exp1,
            "exp2_join_strategy": exp2,
            "exp3_skew_basket_cap": exp3,
            "exp4_storage_zorder": exp4,
        }

        out_json = io_paths["output_json"]
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[WP5-5A] Saved results JSON -> {out_json}")

        generated_figures: list[str] = []
        if not skip_figures:
            if io_paths["eda_summary_json"].exists() and io_paths["storage_benchmark_json"].exists():
                eda_data = json.loads(io_paths["eda_summary_json"].read_text(encoding="utf-8"))
                st_data = json.loads(io_paths["storage_benchmark_json"].read_text(encoding="utf-8"))
                p1 = plot_bigdata_eda_storage(eda_data, st_data, io_paths["fig_eda_storage"])
                generated_figures.append(str(p1))
                print(f"[WP5-5A] Saved figure -> {p1}")
            p2 = plot_bigdata_spark_optimizations(payload, io_paths["fig_spark_opt"])
            generated_figures.append(str(p2))
            print(f"[WP5-5A] Saved figure -> {p2}")

        payload["generated_figures"] = generated_figures
        return payload
    finally:
        if own_spark:
            spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 4 Apache Spark optimization experiments (TASK-BD-04 / WP-5 Batch 5A)."
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run isolated smoke test into data/lakehouse_smoke/")
    parser.add_argument("--driver-memory", type=str, default=None, help="Override spark.driver.memory (e.g., 4g)")
    parser.add_argument("--max-weeks", type=int, default=105, help="Number of recent weeks to include (105 = full dataset)")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON report output override")
    parser.add_argument("--skip-figures", action="store_true", help="Skip matplotlib figure generation")
    args = parser.parse_args()

    run_all_spark_optimizations(
        smoke_test=args.smoke_test,
        driver_memory=args.driver_memory,
        max_weeks=args.max_weeks,
        output_override=args.output,
        skip_figures=args.skip_figures,
    )


if __name__ == "__main__":
    main()
