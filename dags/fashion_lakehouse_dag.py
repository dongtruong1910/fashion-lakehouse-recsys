"""Apache Airflow DAG orchestrating the Fashion Lakehouse Medallion pipeline.

Replaces legacy Apache Oozie XML workflows (`workflow.xml`) with a declarative
Python DAG covering all Big Data lifecycle stages:
1. Source validation (`validate_raw_sources`)
2. Dual-source ingestion (`ingest_bronze_csv` + `ingest_oltp_jdbc` replacing Sqoop)
3. Silver cleansing, customer_idx compression & weekly partitioning (`clean_silver_delta`)
4. Parallel Gold analytics & MLlib processing (`spark_eda_stats`, `build_gold_popularity`,
   `build_gold_cooccurrence`, `train_spark_als`)
5. Online Feature Store synchronization (`sync_gold_to_redis`)
6. End-to-end Delta log & output verification (`verify_lakehouse_outputs`)

Safety rule (A03): default DAG parameter `mode="smoke"` executes every Spark/Redis
job with `--smoke-test` targeting isolated `data/lakehouse_smoke/` and `smoke:*`
Redis keys so production Lakehouse artifacts are never overwritten during demos.
"""

from __future__ import annotations

import json
import os
import shlex
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

DAG_ID = "fashion_lakehouse_medallion_pipeline"
DEFAULT_PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "/opt/project")

# Canonical DAG topology (used both by Airflow DAG construction and offline unit tests)
DAG_EDGES: list[tuple[str, str]] = [
    ("validate_raw_sources", "ingest_bronze_csv"),
    ("validate_raw_sources", "ingest_oltp_jdbc"),
    ("ingest_bronze_csv", "clean_silver_delta"),
    ("ingest_oltp_jdbc", "clean_silver_delta"),
    ("clean_silver_delta", "spark_eda_stats"),
    ("clean_silver_delta", "build_gold_popularity"),
    ("clean_silver_delta", "build_gold_cooccurrence"),
    ("clean_silver_delta", "train_spark_als"),
    ("spark_eda_stats", "sync_gold_to_redis"),
    ("build_gold_popularity", "sync_gold_to_redis"),
    ("build_gold_cooccurrence", "sync_gold_to_redis"),
    ("train_spark_als", "sync_gold_to_redis"),
    ("sync_gold_to_redis", "verify_lakehouse_outputs"),
]


def build_task_shell_command(
    task_id: str,
    mode: str = "smoke",
    project_root: str = DEFAULT_PROJECT_ROOT,
    python_bin: str = "python3",
) -> str:
    """Build deterministic shell command for each Spark/Batch task in the DAG.

    In `smoke` mode every script receives `--smoke-test` (isolated to
    `data/lakehouse_smoke/` and `smoke:*` Redis prefix).
    """
    norm_mode = str(mode).strip().lower()
    if norm_mode not in {"smoke", "full"}:
        raise ValueError(f"Unsupported DAG mode '{mode}'. Expected 'smoke' or 'full'.")

    is_smoke = norm_mode == "smoke"
    smoke_flag = " --smoke-test" if is_smoke else ""
    q_root = shlex.quote(project_root)

    commands: dict[str, str] = {
        "ingest_bronze_csv": (
            f"cd {q_root} && {python_bin} -u spark_jobs/batch/b0_ingest_bronze.py{smoke_flag}"
        ),
        "ingest_oltp_jdbc": (
            f"cd {q_root} && {python_bin} -u spark_jobs/batch/b6_jdbc_postgres_to_bronze.py"
            f"{smoke_flag}{' --seed-demo-row' if is_smoke else ''} --driver-memory 2g"
        ),
        "clean_silver_delta": (
            f"cd {q_root} && {python_bin} -u spark_jobs/batch/b1_clean_silver.py{smoke_flag}"
        ),
        "spark_eda_stats": (
            f"cd {q_root} && {python_bin} -u spark_jobs/batch/b2_eda_stats.py{smoke_flag}"
        ),
        "build_gold_popularity": (
            f"cd {q_root} && {python_bin} -u spark_jobs/batch/b3_popularity.py"
            f"{' --target-weeks 1 --smoke-test' if is_smoke else ' --target-weeks 103 104'}"
        ),
        "build_gold_cooccurrence": (
            f"cd {q_root} && {python_bin} -u spark_jobs/batch/b4_cooccurrence.py"
            f"{' --target-weeks 1 --smoke-test' if is_smoke else ' --target-weeks 103 104'}"
        ),
        "train_spark_als": (
            f"cd {q_root} && {python_bin} -u spark_jobs/batch/b5_als_model.py{smoke_flag}"
        ),
        "sync_gold_to_redis": (
            f"cd {q_root} && {python_bin} -u spark_jobs/batch/b7_sync_gold_to_redis.py"
            f"{smoke_flag} --target-week 104"
        ),
    }

    if task_id not in commands:
        raise KeyError(f"Unknown Bash task_id: {task_id}")
    return commands[task_id]


def validate_raw_sources_callable(**context: Any) -> dict[str, Any]:
    """Verify required H&M raw CSV files and YAML configs exist before ingestion."""
    root = Path(DEFAULT_PROJECT_ROOT)
    params = context.get("params", {}) or {}
    mode = str(params.get("mode", "smoke")).strip().lower()

    required_files = [
        root / "configs" / "paths.yaml",
        root / "configs" / "spark_config.yaml",
        root / "configs" / "class_mapping.yaml",
        root / "configs" / "model_config.yaml",
        root / "data" / "raw" / "hm" / "articles.csv",
        root / "data" / "raw" / "hm" / "customers.csv",
        root / "data" / "raw" / "hm" / "transactions_train.csv",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required raw/config files: {missing}")

    sizes_mb = {
        p.name: round(p.stat().st_size / (1024 * 1024), 2)
        for p in required_files
        if p.suffix == ".csv"
    }
    summary = {
        "mode": mode,
        "project_root": str(root),
        "postgres_host": os.environ.get("POSTGRES_HOST", "localhost"),
        "redis_host": os.environ.get("REDIS_HOST", "localhost"),
        "raw_csv_sizes_mb": sizes_mb,
        "status": "READY",
    }
    print("[validate_raw_sources]", json.dumps(summary, ensure_ascii=False))
    return summary


def verify_lakehouse_outputs_callable(**context: Any) -> dict[str, Any]:
    """Verify Delta transaction logs (`_delta_log`) across Bronze, Silver, and Gold."""
    root = Path(DEFAULT_PROJECT_ROOT)
    params = context.get("params", {}) or {}
    mode = str(params.get("mode", "smoke")).strip().lower()
    lakehouse_dir = root / ("data/lakehouse_smoke" if mode == "smoke" else "data/lakehouse")

    expected_delta_tables = [
        "bronze/articles",
        "bronze/customers",
        "bronze/transactions",
        "bronze/oltp_app_users",
        "bronze/oltp_app_orders",
        "silver/articles",
        "silver/customers",
        "silver/customer_mapping",
        "silver/transactions",
        "gold/popularity_global",
        "gold/popularity_age",
        "gold/cooccurrence_all",
        "gold/cooccurrence_outfit",
        "gold/als_user_factors",
        "gold/als_item_factors",
    ]

    verified: dict[str, int] = {}
    missing_logs: list[str] = []
    for rel in expected_delta_tables:
        delta_log_dir = lakehouse_dir / rel / "_delta_log"
        if not delta_log_dir.exists():
            missing_logs.append(rel)
            continue
        json_commits = list(delta_log_dir.glob("*.json"))
        if not json_commits:
            missing_logs.append(rel)
            continue
        verified[rel] = len(json_commits)

    if missing_logs:
        raise RuntimeError(
            f"Delta verification failed in '{lakehouse_dir}'. Missing _delta_log for: {missing_logs}"
        )

    summary = {
        "mode": mode,
        "lakehouse_dir": str(lakehouse_dir),
        "verified_delta_tables": len(verified),
        "delta_commit_counts": verified,
        "status": "VERIFIED",
    }
    print("[verify_lakehouse_outputs]", json.dumps(summary, ensure_ascii=False))
    return summary


# Build Airflow DAG only when apache-airflow is installed in the runtime environment
try:
    from airflow import DAG
    from airflow.models.param import Param
    from airflow.operators.bash import BashOperator
    from airflow.operators.python import PythonOperator
except ImportError:  # pragma: no cover - allows offline unit testing on Windows .venv
    DAG = None  # type: ignore[assignment]


if DAG is not None:
    default_args = {
        "owner": "fashion-bigdata-team",
        "depends_on_past": False,
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
    }

    with DAG(
        dag_id=DAG_ID,
        description=(
            "Medallion Lakehouse ETL Orchestration (Bronze CSV + PostgreSQL JDBC -> "
            "Silver Delta -> Gold EDA/Popularity/Co-occurrence/Spark ALS -> Redis Sync)"
        ),
        default_args=default_args,
        start_date=datetime(2026, 1, 1),
        schedule="0 2 * * 3",  # Every Wednesday 02:00 UTC aligned with H&M week anchor (Wednesday)
        catchup=False,
        max_active_runs=1,
        max_active_tasks=1,  # Serialize Spark JVMs inside laptop Docker RAM budget
        tags=["bigdata", "lakehouse", "pyspark", "delta-lake", "hm-fashion"],
        params={
            "mode": Param(
                default="smoke",
                type="string",
                enum=["smoke", "full"],
                description=(
                    "Execution mode: 'smoke' writes strictly to data/lakehouse_smoke/ & smoke:* Redis keys; "
                    "'full' runs the production Lakehouse refresh."
                ),
            ),
        },
    ) as dag:
        validate_raw_sources = PythonOperator(
            task_id="validate_raw_sources",
            python_callable=validate_raw_sources_callable,
        )

        # Jinja-templated mode allows runtime switching between 'smoke' and 'full' from Airflow UI
        def _templated_cmd(task_id: str) -> str:
            smoke_cmd = build_task_shell_command(task_id, mode="smoke")
            full_cmd = build_task_shell_command(task_id, mode="full")
            return f"{{% if params.mode == 'full' %}}{full_cmd}{{% else %}}{smoke_cmd}{{% endif %}}"

        ingest_bronze_csv = BashOperator(
            task_id="ingest_bronze_csv",
            bash_command=_templated_cmd("ingest_bronze_csv"),
        )

        ingest_oltp_jdbc = BashOperator(
            task_id="ingest_oltp_jdbc",
            bash_command=_templated_cmd("ingest_oltp_jdbc"),
        )

        clean_silver_delta = BashOperator(
            task_id="clean_silver_delta",
            bash_command=_templated_cmd("clean_silver_delta"),
        )

        spark_eda_stats = BashOperator(
            task_id="spark_eda_stats",
            bash_command=_templated_cmd("spark_eda_stats"),
        )

        build_gold_popularity = BashOperator(
            task_id="build_gold_popularity",
            bash_command=_templated_cmd("build_gold_popularity"),
        )

        build_gold_cooccurrence = BashOperator(
            task_id="build_gold_cooccurrence",
            bash_command=_templated_cmd("build_gold_cooccurrence"),
        )

        train_spark_als = BashOperator(
            task_id="train_spark_als",
            bash_command=_templated_cmd("train_spark_als"),
        )

        sync_gold_to_redis = BashOperator(
            task_id="sync_gold_to_redis",
            bash_command=_templated_cmd("sync_gold_to_redis"),
        )

        verify_lakehouse_outputs = PythonOperator(
            task_id="verify_lakehouse_outputs",
            python_callable=verify_lakehouse_outputs_callable,
        )

        validate_raw_sources >> [ingest_bronze_csv, ingest_oltp_jdbc] >> clean_silver_delta
        (
            clean_silver_delta
            >> [spark_eda_stats, build_gold_popularity, build_gold_cooccurrence, train_spark_als]
            >> sync_gold_to_redis
            >> verify_lakehouse_outputs
        )
