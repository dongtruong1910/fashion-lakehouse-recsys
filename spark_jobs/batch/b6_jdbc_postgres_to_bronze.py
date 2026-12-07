"""Job B6: Spark JDBC Ingestion from PostgreSQL 16 (ACID OLTP) -> Delta Lake Bronze Layer.

Replaces legacy Apache Sqoop in the Big Data Lakehouse architecture by pulling the 4 OLTP tables
(`app_users`, `app_cart_items`, `app_orders`, `app_order_items`) via `spark.read.format("jdbc")`
into `data/lakehouse/bronze/oltp_{table}` (or `data/lakehouse_smoke/bronze/oltp_{table}`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import uuid

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.spark_session import build_spark_session
from spark_jobs.streaming.s1_stream_processor import merge_streaming_benchmark_json
from src.utils.config import get_paths_config

POSTGRES_OLTP_TABLES: tuple[str, ...] = (
    "app_users",
    "app_cart_items",
    "app_orders",
    "app_order_items",
)


def load_dotenv_file(dotenv_path: Path | None = None) -> dict[str, str]:
    """Minimal zero-dependency `.env` parser."""
    path = dotenv_path or (repo_root / ".env")
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def resolve_postgres_connection(dotenv_path: Path | None = None) -> dict[str, str]:
    """Resolve PostgreSQL connection parameters from env vars > `.env` > `docker-compose.yml` defaults."""
    file_env = load_dotenv_file(dotenv_path)

    def _get(key: str, default: str) -> str:
        return os.environ.get(key) or file_env.get(key) or default

    host = _get("POSTGRES_HOST", "localhost")
    port = _get("POSTGRES_PORT", "5432")
    db = _get("POSTGRES_DB", "fashion_app")
    user = _get("POSTGRES_USER", "fashion_user")
    password = _get("POSTGRES_PASSWORD", "fashion_pass")
    return {
        "host": host,
        "port": port,
        "db": db,
        "user": user,
        "password": password,
        "jdbc_url": f"jdbc:postgresql://{host}:{port}/{db}",
        "driver": "org.postgresql.Driver",
    }


def resolve_jdbc_bronze_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> dict[str, Any]:
    """Resolve isolated Delta Bronze output directories and JSON report path (Finding A03)."""
    tables_dir = Path(paths["reports"]["tables_dir"])
    prod_report = tables_dir / "streaming_benchmark.json"
    prod_bronze_base = Path(paths["lakehouse"]["base_dir"]) / "bronze"
    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_bronze_base = smoke_base / "bronze"

    if not smoke_test:
        out_json = Path(output_override) if output_override else prod_report
        return {
            "bronze_tables": {t: prod_bronze_base / f"oltp_{t}" for t in POSTGRES_OLTP_TABLES},
            "output_json": out_json,
        }

    smoke_report = smoke_base / "reports" / "streaming_benchmark_smoke.json"
    out_json = Path(output_override) if output_override else smoke_report
    if out_json.resolve() == prod_report.resolve() or out_json.resolve().parent == tables_dir.resolve():
        raise ValueError(
            f"Safety violation (A03): smoke JDBC run cannot overwrite production report '{out_json}'."
        )

    smoke_tables = {t: smoke_bronze_base / f"oltp_{t}" for t in POSTGRES_OLTP_TABLES}
    for t, sp in smoke_tables.items():
        if sp.resolve() == (prod_bronze_base / f"oltp_{t}").resolve():
            raise ValueError(f"Safety violation (A03): smoke Bronze path equals production path for {t}.")

    return {
        "bronze_tables": smoke_tables,
        "output_json": out_json,
    }


def _connect_postgres(pg_cfg: dict[str, str]) -> Any:
    """Connect to PostgreSQL supporting both psycopg (v3) and psycopg2 drivers."""
    conn_kwargs = {
        "host": pg_cfg["host"],
        "port": int(pg_cfg["port"]),
        "dbname": pg_cfg["db"],
        "user": pg_cfg["user"],
        "password": pg_cfg["password"],
    }
    try:
        import psycopg

        return psycopg.connect(**conn_kwargs)
    except ImportError:
        import psycopg2

        return psycopg2.connect(**conn_kwargs)


def _seed_demo_oltp_rows(pg_cfg: dict[str, str]) -> dict[str, str]:
    """Insert 1 deterministic demo user, cart item, order, and order item for JDBC verification."""
    demo_user_id = str(uuid.uuid4())
    demo_order_id = str(uuid.uuid4())
    demo_suffix = demo_user_id.split("-")[0]
    demo_username = f"jdbc_verify_{demo_suffix}"
    demo_customer_id = f"demo_jdbc_{demo_suffix}"

    conn = _connect_postgres(pg_cfg)
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO app_users (user_id, username, password_hash, customer_id, age, age_bucket)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (demo_user_id, demo_username, "demo_hash_not_for_login", demo_customer_id, 26, "23-30"),
                )
                cur.execute(
                    """
                    INSERT INTO app_cart_items (user_id, article_id, quantity, unit_price)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (demo_user_id, "0108775015", 1, 0.0169),
                )
                cur.execute(
                    """
                    INSERT INTO app_orders (order_id, user_id, total_amount, sales_channel_id, status)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (demo_order_id, demo_user_id, 0.0169, 2, "PAID"),
                )
                cur.execute(
                    """
                    INSERT INTO app_order_items (order_id, article_id, quantity, unit_price)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (demo_order_id, "0108775015", 1, 0.0169),
                )
        return {"user_id": demo_user_id, "order_id": demo_order_id}
    finally:
        conn.close()


def _cleanup_demo_oltp_rows(pg_cfg: dict[str, str], ids: dict[str, str]) -> None:
    """Clean up demo verification rows from PostgreSQL in FK-safe order."""
    conn = _connect_postgres(pg_cfg)
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM app_order_items WHERE order_id = %s", (ids["order_id"],))
                cur.execute("DELETE FROM app_orders WHERE order_id = %s", (ids["order_id"],))
                cur.execute("DELETE FROM app_cart_items WHERE user_id = %s", (ids["user_id"],))
                cur.execute("DELETE FROM app_users WHERE user_id = %s", (ids["user_id"],))
    finally:
        conn.close()


def run_jdbc_postgres_to_bronze(
    smoke_test: bool = False,
    seed_demo_row: bool = False,
    driver_memory: str = "2g",
    output_override: str | None = None,
    spark: Any = None,
) -> dict[str, Any]:
    """Ingest all 4 PostgreSQL OLTP tables into Delta Lake Bronze via Spark JDBC."""
    t_total = time.perf_counter()
    paths = get_paths_config()
    io_paths = resolve_jdbc_bronze_paths(
        paths=paths,
        smoke_test=smoke_test,
        output_override=output_override,
    )
    pg_cfg = resolve_postgres_connection()

    do_seed = seed_demo_row or smoke_test
    seeded_ids: dict[str, str] | None = None
    own_spark = spark is None
    table_stats: dict[str, dict[str, Any]] = {}
    try:
        if do_seed:
            seeded_ids = _seed_demo_oltp_rows(pg_cfg)
            print(f"[B6-JDBC] Inserted temporary verification rows into PostgreSQL: {seeded_ids}")

        if own_spark:
            spark = build_spark_session(
                app_name="B6_JDBC_Postgres_To_Bronze",
                include_kafka=False,
                include_jdbc=True,
                driver_memory=driver_memory,
            )

        for table in POSTGRES_OLTP_TABLES:
            t0 = time.perf_counter()
            df = (
                spark.read.format("jdbc")
                .option("url", pg_cfg["jdbc_url"])
                .option("dbtable", table)
                .option("user", pg_cfg["user"])
                .option("password", pg_cfg["password"])
                .option("driver", pg_cfg["driver"])
                .load()
            )
            target_dir = io_paths["bronze_tables"][table]
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            (
                df.write.format("delta")
                .mode("overwrite")
                .option("overwriteSchema", "true")
                .save(str(target_dir))
            )
            verified_rows = int(spark.read.format("delta").load(str(target_dir)).count())
            elapsed = round(time.perf_counter() - t0, 4)
            table_stats[table] = {
                "rows": verified_rows,
                "elapsed_sec": elapsed,
                "target_path": str(target_dir).replace("\\", "/"),
            }
            print(f"[B6-JDBC] {table}: {verified_rows} rows -> {target_dir} ({elapsed}s)")

        result = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_mode": "smoke_test" if smoke_test else "full",
            "seeded_demo_row": bool(do_seed),
            "jdbc_url": pg_cfg["jdbc_url"],
            "driver": pg_cfg["driver"],
            "tables": table_stats,
            "total_rows": sum(v["rows"] for v in table_stats.values()),
            "total_elapsed_sec": round(time.perf_counter() - t_total, 4),
        }
        merge_streaming_benchmark_json(
            io_paths["output_json"],
            {"spark_jdbc_postgres_to_bronze": result},
        )
        print(f"[B6-JDBC] Recorded summary -> {io_paths['output_json']}")
        return result
    finally:
        if own_spark and spark is not None:
            spark.stop()
        if seeded_ids is not None:
            try:
                _cleanup_demo_oltp_rows(pg_cfg, seeded_ids)
                print("[B6-JDBC] Cleaned up temporary demo rows from PostgreSQL.")
            except Exception as exc:
                print(f"[B6-JDBC] Warning cleaning up demo rows: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest PostgreSQL 16 OLTP tables into Delta Bronze via Spark JDBC (WP-5 Batch 5B)."
    )
    parser.add_argument("--smoke-test", action="store_true", help="Write isolated Delta tables into data/lakehouse_smoke/")
    parser.add_argument("--seed-demo-row", action="store_true", help="Insert 1 temporary demo order to verify non-empty JDBC pull, then clean up")
    parser.add_argument("--driver-memory", type=str, default="2g")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    run_jdbc_postgres_to_bronze(
        smoke_test=args.smoke_test,
        seed_demo_row=args.seed_demo_row,
        driver_memory=args.driver_memory,
        output_override=args.output,
    )


if __name__ == "__main__":
    main()
