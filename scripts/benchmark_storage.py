"""Storage benchmark script comparing CSV vs Parquet vs Delta Lake.

Measures:
1. Storage footprint on disk (bytes, MB, GB).
2. Compression ratio relative to raw CSV.
3. Query scan time (filter and aggregation).

Outputs verified metrics to reports/tables/storage_benchmark.json.
Golden Rule #1: Zero Hallucinated Metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session
from src.utils.config import get_paths_config


def get_dir_size_bytes(dir_path: Path | str) -> int:
    """Calculate total size of all files in a directory recursively."""
    path = Path(dir_path)
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for entry in path.rglob("*"):
        if entry.is_file():
            total += entry.stat().st_size
    return total


def run_storage_benchmark(
    use_smoke: bool = False,
    output_path: str = "reports/tables/storage_benchmark.json",
) -> dict[str, Any]:
    """Execute quantitative storage comparison between CSV, Parquet, and Delta Lake."""
    paths = get_paths_config()
    raw_csvs = {
        "articles": Path(paths["raw"]["articles_csv"]),
        "customers": Path(paths["raw"]["customers_csv"]),
        "transactions": Path(paths["raw"]["transactions_csv"]),
    }

    base_dir = (
        Path(paths["lakehouse"]["smoke_base_dir"])
        if use_smoke
        else Path(paths["lakehouse"]["base_dir"])
    )

    delta_bronze = {
        "articles": base_dir / "bronze" / "articles",
        "customers": base_dir / "bronze" / "customers",
        "transactions": base_dir / "bronze" / "transactions",
    }

    delta_silver = {
        "articles": base_dir / "silver" / "articles",
        "customers": base_dir / "silver" / "customers",
        "customer_mapping": base_dir / "silver" / "customer_mapping",
        "transactions": base_dir / "silver" / "transactions",
    }

    # 1. Measure raw CSV sizes
    csv_sizes = {}
    for name, p in raw_csvs.items():
        if p.exists():
            bytes_size = p.stat().st_size
            csv_sizes[name] = {
                "size_bytes": bytes_size,
                "size_mb": round(bytes_size / (1024 * 1024), 2),
            }
        else:
            csv_sizes[name] = {"size_bytes": 0, "size_mb": 0.0}

    total_csv_bytes = sum(v["size_bytes"] for v in csv_sizes.values())

    # 2. Measure Delta Bronze sizes
    bronze_sizes = {}
    for name, p in delta_bronze.items():
        b_size = get_dir_size_bytes(p)
        bronze_sizes[name] = {
            "size_bytes": b_size,
            "size_mb": round(b_size / (1024 * 1024), 2),
        }

    total_bronze_bytes = sum(v["size_bytes"] for v in bronze_sizes.values())

    # 3. Measure Delta Silver sizes
    silver_sizes = {}
    for name, p in delta_silver.items():
        s_size = get_dir_size_bytes(p)
        silver_sizes[name] = {
            "size_bytes": s_size,
            "size_mb": round(s_size / (1024 * 1024), 2),
        }

    total_silver_bytes = sum(v["size_bytes"] for v in silver_sizes.values())

    # 4. Measure Scan/Query Performance with Spark
    spark = build_spark_session("StorageBenchmark")
    query_benchmarks: dict[str, Any] = {}

    try:
        # Check if silver transactions exists
        silver_tx_path = delta_silver["transactions"]
        if silver_tx_path.exists():
            df_silver_tx = spark.read.format("delta").load(str(silver_tx_path))

            # Query 1: Full table count
            t0 = time.perf_counter()
            total_rows = df_silver_tx.count()
            count_time_s = time.perf_counter() - t0

            # Query 2: Filter by week_num partition
            t0 = time.perf_counter()
            w103_count = df_silver_tx.filter("week_num = 103").count()
            partition_filter_time_s = time.perf_counter() - t0

            # Query 3: Aggregation by channel
            t0 = time.perf_counter()
            agg_res = (
                df_silver_tx.groupBy("sales_channel_id")
                .count()
                .collect()
            )
            agg_time_s = time.perf_counter() - t0

            query_benchmarks["silver_transactions"] = {
                "total_rows": total_rows,
                "full_scan_count_sec": round(count_time_s, 4),
                "partition_filter_week103_count": w103_count,
                "partition_filter_week103_sec": round(partition_filter_time_s, 4),
                "aggregation_groupby_channel_sec": round(agg_time_s, 4),
            }
    finally:
        spark.stop()

    # 5. Compute compression ratios
    compression_ratios = {}
    if total_bronze_bytes > 0 and total_csv_bytes > 0:
        compression_ratios["raw_csv_to_delta_bronze"] = round(
            total_csv_bytes / total_bronze_bytes, 2
        )
    if total_silver_bytes > 0 and total_csv_bytes > 0:
        compression_ratios["raw_csv_to_delta_silver"] = round(
            total_csv_bytes / total_silver_bytes, 2
        )

    # 6. Build final report object
    report = {
        "report_id": "storage_benchmark",
        "seed": 42,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke_test" if use_smoke else "full_production",
        "summary": {
            "total_raw_csv_mb": round(total_csv_bytes / (1024 * 1024), 2),
            "total_raw_csv_gb": round(total_csv_bytes / (1024 * 1024 * 1024), 2),
            "total_delta_bronze_mb": round(total_bronze_bytes / (1024 * 1024), 2),
            "total_delta_silver_mb": round(total_silver_bytes / (1024 * 1024), 2),
            "compression_ratios": compression_ratios,
        },
        "raw_csv_tables": csv_sizes,
        "delta_bronze_tables": bronze_sizes,
        "delta_silver_tables": silver_sizes,
        "query_performance": query_benchmarks,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Benchmark results successfully saved to {out_file}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Lakehouse storage benchmark.")
    parser.add_argument(
        "--smoke-test", action="store_true", help="Benchmark smoke test tables."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/tables/storage_benchmark.json",
        help="Path to output json report.",
    )
    args = parser.parse_args()
    run_storage_benchmark(use_smoke=args.smoke_test, output_path=args.output)

