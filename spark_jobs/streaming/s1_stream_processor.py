"""Job S1-S4: Spark Structured Streaming processor with 10m Watermark, 15m/1m Sliding Window, and Idempotent Redis Sink.

Preserves 100% backwards-compatibility for:
- `get_kafka_event_spark_schema()`
- `record_session_event_idempotent()`
- `publish_trending_window_snapshot()`

Strictly uses native Catalyst JVM expressions (ZERO Python UDFs) for Windows stability and throughput.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Any

import numpy as np

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.experiments.spark_optimizations import collect_hardware_metadata
from spark_jobs.spark_session import build_spark_session
from src.utils.config import get_model_config, get_paths_config, get_spark_config
from src.utils.id_utils import normalize_article_id, validate_customer_id


def get_kafka_event_spark_schema() -> Any:
    """Return PySpark StructType matching `FashionEvent` in `src/contracts/schemas.py`."""
    from pyspark.sql.types import FloatType, IntegerType, StringType, StructField, StructType

    return StructType(
        [
            StructField("event_id", StringType(), False),
            StructField("event_time", StringType(), False),
            StructField("ingest_time", StringType(), False),
            StructField("customer_id", StringType(), False),
            StructField("article_id", StringType(), False),
            StructField("event_type", StringType(), False),
            StructField("source", StringType(), False),
            StructField("price", FloatType(), True),
            StructField("sales_channel_id", IntegerType(), True),
            StructField("original_t_dat", StringType(), True),
            StructField("dwell_time_ms", IntegerType(), True),
        ]
    )


def record_session_event_idempotent(
    redis_client: Any,
    event_id: str,
    customer_id: str,
    article_id: str | int,
    max_recent_items: int = 50,
    session_ttl_seconds: int = 7 * 86400,
    dedup_ttl_seconds: int = 86400,
) -> bool:
    """Atomically deduplicate `event_id` before pushing `article_id` to `user:{customer_id}:recent` (Finding A09).

    Ensures that even if both the FastAPI `/api/v1/events` fast-path and Spark `foreachBatch` retry
    process the same `event_id`, the session list is updated at most once.

    Returns:
        True if the event was newly applied, False if it was already processed.
    """
    cust = validate_customer_id(customer_id, allow_demo_id=True)
    art = normalize_article_id(article_id)
    dedup_key = f"event:seen:{event_id}"
    session_key = f"user:{cust}:recent"

    is_new = redis_client.set(dedup_key, "1", nx=True, ex=dedup_ttl_seconds)
    if not is_new:
        return False

    pipe = redis_client.pipeline(transaction=True)
    pipe.lpush(session_key, art)
    pipe.ltrim(session_key, 0, max_recent_items - 1)
    pipe.expire(session_key, session_ttl_seconds)
    pipe.execute()
    return True


def publish_trending_window_snapshot(
    redis_client: Any,
    window_rows: Iterable[dict[str, Any]],
    key_prefix: str = "trend:15m",
    ttl_seconds: int = 1800,
) -> dict[str, Any]:
    """Publish only the latest sliding-window snapshot to Redis using idempotent replacement (Finding A09).

    Each row in `window_rows` must provide `window_end` (ISO string or comparable), `article_id`,
    `score` (float), and optional `detector_class`.
    """
    rows = list(window_rows)
    if not rows:
        return {"published_window_end": None, "num_items": 0}

    latest_window_end = max(str(r["window_end"]) for r in rows)
    latest_rows = [r for r in rows if str(r["window_end"]) == latest_window_end]

    global_scores: dict[str, float] = {}
    by_class: dict[str, dict[str, float]] = {}
    for r in latest_rows:
        aid = normalize_article_id(r["article_id"])
        sc = float(r["score"])
        global_scores[aid] = sc
        det_cls = str(r.get("detector_class") or "").strip()
        if det_cls:
            by_class.setdefault(det_cls, {})[aid] = sc

    pipe = redis_client.pipeline(transaction=True)
    if global_scores:
        pipe.delete(key_prefix)
        pipe.zadd(key_prefix, global_scores)
        pipe.expire(key_prefix, ttl_seconds)

    for det_cls, cls_scores in by_class.items():
        cls_key = f"{key_prefix}:{det_cls}"
        pipe.delete(cls_key)
        pipe.zadd(cls_key, cls_scores)
        pipe.expire(cls_key, ttl_seconds)

    pipe.set(f"{key_prefix}:version", latest_window_end, ex=ttl_seconds)
    pipe.execute()
    return {"published_window_end": latest_window_end, "num_items": len(global_scores)}


def compute_event_weight_expr() -> Any:
    """Return a pure Catalyst Spark SQL Column computing behavioral event weight (NO Python UDF).

    Base weights:
    - `view`: 1.0
    - `click`: 2.0
    - `add_to_cart`: 4.0
    - `purchase`: 6.0

    Dwell bonus:
    - If `dwell_time_ms IS NOT NULL AND dwell_time_ms >= 5000`:
      adds `least(dwell_time_ms / 15000.0, 2.0)`.
    """
    from pyspark.sql import functions as F

    base_weight = (
        F.when(F.col("event_type") == F.lit("view"), F.lit(1.0))
        .when(F.col("event_type") == F.lit("click"), F.lit(2.0))
        .when(F.col("event_type") == F.lit("add_to_cart"), F.lit(4.0))
        .when(F.col("event_type") == F.lit("purchase"), F.lit(6.0))
        .otherwise(F.lit(1.0))
    )
    dwell_bonus = F.when(
        F.col("dwell_time_ms").isNotNull() & (F.col("dwell_time_ms") >= F.lit(5000)),
        F.least(F.col("dwell_time_ms").cast("double") / F.lit(15000.0), F.lit(2.0)),
    ).otherwise(F.lit(0.0))
    return (base_weight + dwell_bonus).cast("double")


def build_parsed_events_df(kafka_df: Any) -> Any:
    """Parse raw Kafka DataFrame (`value` bytes/string) into validated event columns via Catalyst."""
    from pyspark.sql import functions as F

    schema = get_kafka_event_spark_schema()
    trimmed_aid = F.trim(F.col("article_id"))
    return (
        kafka_df.select(F.from_json(F.col("value").cast("string"), schema).alias("ev"))
        .select("ev.*")
        .filter(
            F.col("event_id").isNotNull()
            & F.col("customer_id").isNotNull()
            & (F.length(F.trim(F.col("customer_id"))) > F.lit(0))
            & F.col("article_id").isNotNull()
            & trimmed_aid.rlike("^[0-9]{1,10}$")
            & (trimmed_aid.cast("long") > F.lit(0))
        )
        .withColumn("article_id", F.lpad(trimmed_aid, 10, "0"))
        .withColumn("event_ts", F.to_timestamp(F.col("event_time")))
        .withColumn("ingest_ts", F.to_timestamp(F.col("ingest_time")))
        .withColumn("event_weight", compute_event_weight_expr())
        .filter(F.col("event_ts").isNotNull())
    )


def build_streaming_kpi_mapping(
    *,
    events_per_sec: float,
    online_share: float,
    total_events_processed: int,
    latencies_ms: list[float],
    last_updated: str,
) -> dict[str, str]:
    """Build Redis HASH mapping for `metrics:streaming:kpi` aligned with Backend & Tab 3."""
    clean_lat = [float(x) for x in latencies_ms if math.isfinite(float(x)) and float(x) >= 0.0]
    if clean_lat:
        arr = np.asarray(clean_lat, dtype=np.float64)
        p50_ms = round(float(np.percentile(arr, 50)), 2)
        p95_ms = round(float(np.percentile(arr, 95)), 2)
    else:
        p50_ms = 0.0
        p95_ms = 0.0
    return {
        "events_per_sec": str(round(float(events_per_sec), 2)),
        "online_share": str(round(float(online_share), 4)),
        "total_events_processed": str(int(total_events_processed)),
        "total_events": str(int(total_events_processed)),
        "p50_latency_ms": str(p50_ms),
        "p95_latency_ms": str(p95_ms),
        "last_updated": str(last_updated),
    }


def resolve_streaming_paths(
    paths: dict[str, Any],
    spark_cfg: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> dict[str, Path]:
    """Resolve isolated Bronze sink, checkpoint, and benchmark report paths (Finding A03)."""
    tables_dir = Path(paths["reports"]["tables_dir"])
    prod_report = tables_dir / "streaming_benchmark.json"
    prod_bronze = Path(paths["lakehouse"]["bronze"]["events_stream"])
    prod_ckpt_root = Path(spark_cfg.get("streaming", {}).get("checkpoint_dir", "data/lakehouse/checkpoints/streaming"))
    silver_articles = Path(paths["lakehouse"]["silver"]["articles"])

    if not smoke_test:
        out_json = Path(output_override) if output_override else prod_report
        return {
            "bronze_events_stream": prod_bronze,
            "checkpoint_bronze": prod_ckpt_root / "bronze",
            "checkpoint_trending": prod_ckpt_root / "trending",
            "checkpoint_session": prod_ckpt_root / "session",
            "silver_articles": silver_articles,
            "output_json": out_json,
        }

    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_report = smoke_base / "reports" / "streaming_benchmark_smoke.json"
    out_json = Path(output_override) if output_override else smoke_report
    if out_json.resolve() == prod_report.resolve() or out_json.resolve().parent == tables_dir.resolve():
        raise ValueError(
            f"Safety violation (A03): smoke streaming run cannot overwrite production report '{out_json}'."
        )

    return {
        "bronze_events_stream": smoke_base / "bronze" / "events_stream",
        "checkpoint_bronze": smoke_base / "checkpoints" / "streaming" / "bronze",
        "checkpoint_trending": smoke_base / "checkpoints" / "streaming" / "trending",
        "checkpoint_session": smoke_base / "checkpoints" / "streaming" / "session",
        "silver_articles": silver_articles,
        "output_json": out_json,
    }


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_streaming_benchmark(
    latencies_ms: Sequence[float],
    total_events: int,
    duration_sec: float,
    online_events: int = 0,
    dedup_applied: int = 0,
    dedup_skipped: int = 0,
    micro_batches: int = 0,
    trending_publishes: int = 0,
    bronze_rows_written: int = 0,
    redis_keys_verified: dict[str, Any] | None = None,
    hardware: dict[str, Any] | None = None,
    seed: int = 42,
    run_mode: str = "full",
) -> dict[str, Any]:
    """Build a finite (no NaN/Inf) streaming benchmark summary dictionary."""
    clean_lat = sorted(
        max(0.0, float(x))
        for x in latencies_ms
        if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
    )
    safe_dur = max(float(duration_sec), 1e-6) if math.isfinite(float(duration_sec)) else 1.0
    eps = round(float(total_events) / safe_dur, 4) if total_events > 0 else 0.0
    online_share = round(float(online_events) / float(total_events), 4) if total_events > 0 else 0.0

    p50 = round(_percentile(clean_lat, 50.0), 2) if clean_lat else 0.0
    p95 = round(_percentile(clean_lat, 95.0), 2) if clean_lat else 0.0
    mean_ms = round(sum(clean_lat) / len(clean_lat), 2) if clean_lat else 0.0
    max_ms = round(clean_lat[-1], 2) if clean_lat else 0.0

    return {
        "report_id": "streaming_benchmark",
        "seed": int(seed),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_mode": run_mode,
        "total_events": int(total_events),
        "duration_sec": round(safe_dur, 3),
        "throughput_eps": eps,
        "online_share": online_share,
        "dedup_applied": int(dedup_applied),
        "dedup_skipped": int(dedup_skipped),
        "micro_batches_processed": int(micro_batches),
        "trending_window_publishes": int(trending_publishes),
        "latency_samples": int(len(clean_lat)),
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "latency_mean_ms": mean_ms,
        "latency_max_ms": max_ms,
        "bronze_rows_written": int(bronze_rows_written),
        "redis_keys_verified": redis_keys_verified or {},
        "hardware": hardware or {},
    }


def merge_streaming_benchmark_json(output_path: str | Path, updates: dict[str, Any]) -> Path:
    """Safely merge top-level blocks into `streaming_benchmark.json` without clobbering sibling jobs."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if out.exists():
        try:
            existing = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(updates)
    out.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def run_streaming_pipeline(
    max_duration_sec: int = 75,
    starting_offsets: str = "latest",
    smoke_test: bool = False,
    driver_memory: str | None = None,
    shuffle_partitions: int | None = None,
    bootstrap_servers: str | None = None,
    topic: str | None = None,
    redis_host: str = "localhost",
    redis_port: int = 6379,
    redis_db: int = 0,
    reset_checkpoints: bool = False,
    output_override: str | None = None,
) -> dict[str, Any]:
    """Run Bronze Delta Sink + 15m/1m Sliding Window Trending + Idempotent Session/KPI Streaming."""
    import redis
    from pyspark.sql import functions as F

    paths = get_paths_config()
    spark_cfg = get_spark_config()
    stream_cfg = spark_cfg.get("streaming", {})
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))

    io_paths = resolve_streaming_paths(
        paths=paths,
        spark_cfg=spark_cfg,
        smoke_test=smoke_test,
        output_override=output_override,
    )

    eff_driver_mem = driver_memory or str(stream_cfg.get("driver_memory", "2g"))
    eff_shuffle_parts = int(shuffle_partitions or stream_cfg.get("shuffle_partitions", 16))
    eff_bootstrap = bootstrap_servers or os.environ.get(
        "KAFKA_BOOTSTRAP_SERVERS", str(stream_cfg.get("kafka_bootstrap_servers", "localhost:9092"))
    )
    eff_topic = topic or os.environ.get("KAFKA_TOPIC_EVENTS", str(stream_cfg.get("topic", "fashion-events")))
    trigger_interval = "3 seconds" if smoke_test else str(stream_cfg.get("trigger_processing_time", "5 seconds"))
    watermark_delay = str(stream_cfg.get("watermark_delay", "10 minutes"))
    window_duration = str(stream_cfg.get("window_duration", "15 minutes"))
    slide_duration = str(stream_cfg.get("slide_duration", "1 minute"))

    if reset_checkpoints or smoke_test:
        for ckpt_key in ("checkpoint_bronze", "checkpoint_trending", "checkpoint_session"):
            if io_paths[ckpt_key].exists():
                shutil.rmtree(io_paths[ckpt_key], ignore_errors=True)
        if smoke_test and io_paths["bronze_events_stream"].exists():
            shutil.rmtree(io_paths["bronze_events_stream"], ignore_errors=True)

    redis_client = redis.Redis(host=redis_host, port=redis_port, db=redis_db, decode_responses=True)
    redis_client.ping()

    trend_prefix = "smoke:trend:15m" if smoke_test else "trend:15m"
    kpi_key = "smoke:metrics:streaming:kpi" if smoke_test else "metrics:streaming:kpi"

    spark = build_spark_session(
        app_name="S1_Fashion_Structured_Streaming",
        include_kafka=True,
        include_jdbc=False,
        driver_memory=eff_driver_mem,
        extra_conf={
            "spark.sql.shuffle.partitions": str(eff_shuffle_parts),
            "spark.sql.streaming.stateStore.providerClass": (
                "org.apache.spark.sql.execution.streaming.state.HDFSBackedStateStoreProvider"
            ),
        },
    )

    state_lock = threading.Lock()
    metrics_state: dict[str, Any] = {
        "total_events": 0,
        "online_events": 0,
        "dedup_applied": 0,
        "dedup_skipped": 0,
        "micro_batches": 0,
        "trending_publishes": 0,
        "latencies_ms": [],
        "first_event_wall": None,
        "last_event_wall": None,
        "sample_customer_id": None,
    }

    try:
        df_art_lookup = (
            spark.read.format("delta")
            .load(str(io_paths["silver_articles"]))
            .select("article_id", "detector_class")
            .cache()
        )
        _ = df_art_lookup.count()

        def _make_kafka_source() -> Any:
            return (
                spark.readStream.format("kafka")
                .option("kafka.bootstrap.servers", eff_bootstrap)
                .option("subscribe", eff_topic)
                .option("startingOffsets", starting_offsets)
                .option("failOnDataLoss", "false")
                .load()
            )

        bronze_rows_before = 0
        if io_paths["bronze_events_stream"].exists():
            try:
                bronze_rows_before = int(
                    spark.read.format("delta").load(str(io_paths["bronze_events_stream"])).count()
                )
            except Exception:
                bronze_rows_before = 0

        # Query A: Bronze Delta Lake Sink (append)
        parsed_bronze = build_parsed_events_df(_make_kafka_source())
        q_bronze = (
            parsed_bronze.writeStream.format("delta")
            .queryName("q1_bronze_delta_sink")
            .outputMode("append")
            .option("checkpointLocation", str(io_paths["checkpoint_bronze"]))
            .trigger(processingTime=trigger_interval)
            .start(str(io_paths["bronze_events_stream"]))
        )

        # Query B1: 15m/1m Sliding Window Trending -> Atomic Redis Snapshot
        parsed_trend = build_parsed_events_df(_make_kafka_source()).withWatermark(
            "event_ts", watermark_delay
        )
        windowed_trend = (
            parsed_trend.join(F.broadcast(df_art_lookup), on="article_id", how="left")
            .withColumn("detector_class", F.coalesce(F.col("detector_class"), F.lit("other")))
            .groupBy(
                F.window(F.col("event_ts"), window_duration, slide_duration).alias("win"),
                F.col("article_id"),
                F.col("detector_class"),
            )
            .agg(F.sum("event_weight").alias("score"))
            .select(
                F.date_format(F.col("win.end"), "yyyy-MM-dd'T'HH:mm:ss'Z'").alias("window_end"),
                F.col("article_id"),
                F.col("detector_class"),
                F.col("score"),
            )
        )

        def _foreach_trending_batch(batch_df: Any, batch_id: int) -> None:
            rows = batch_df.collect()
            if not rows:
                return
            payload_rows: list[dict[str, Any]] = []
            for r in rows:
                try:
                    aid_norm = normalize_article_id(str(r["article_id"]))
                except ValueError:
                    continue
                payload_rows.append(
                    {
                        "window_end": str(r["window_end"]),
                        "article_id": aid_norm,
                        "detector_class": str(r["detector_class"]),
                        "score": float(r["score"]),
                    }
                )
            if not payload_rows:
                return
            pub = publish_trending_window_snapshot(
                redis_client=redis_client,
                window_rows=payload_rows,
                key_prefix=trend_prefix,
                ttl_seconds=1800,
            )
            with state_lock:
                metrics_state["trending_publishes"] += 1
            print(
                f"[S1][Trending batch={batch_id}] published window_end={pub['published_window_end']} "
                f"items={pub['num_items']}"
            )

        q_trending = (
            windowed_trend.writeStream.queryName("q2_redis_trending_15m")
            .outputMode("complete")
            .option("checkpointLocation", str(io_paths["checkpoint_trending"]))
            .trigger(processingTime=trigger_interval)
            .foreachBatch(_foreach_trending_batch)
            .start()
        )

        # Query B2: Idempotent Session Recent + KPI & Processing Latency Metrics
        parsed_session = build_parsed_events_df(_make_kafka_source())

        def _foreach_session_kpi_batch(batch_df: Any, batch_id: int) -> None:
            rows = batch_df.select(
                "event_id",
                "customer_id",
                "article_id",
                "sales_channel_id",
                "ingest_time",
            ).collect()
            if not rows:
                return

            now_dt = datetime.now(timezone.utc)
            now_wall = time.perf_counter()
            batch_latencies: list[float] = []
            batch_online = 0
            applied = 0
            skipped = 0
            sample_cust = None

            for r in rows:
                ev_id = str(r["event_id"])
                cust_id = str(r["customer_id"])
                art_id = str(r["article_id"])
                ch_id = int(r["sales_channel_id"]) if r["sales_channel_id"] is not None else 2
                if ch_id == 2:
                    batch_online += 1
                if sample_cust is None:
                    sample_cust = cust_id

                # In smoke test, isolate session keys via demo prefix if needed, else use contract key
                try:
                    if smoke_test:
                        is_new = record_session_event_idempotent(
                            redis_client,
                            event_id=f"smoke:{ev_id}",
                            customer_id="demo_smoke_stream",
                            article_id=art_id,
                        )
                    else:
                        is_new = record_session_event_idempotent(
                            redis_client,
                            event_id=ev_id,
                            customer_id=cust_id,
                            article_id=art_id,
                        )
                except ValueError:
                    skipped += 1
                    continue
                if is_new:
                    applied += 1
                else:
                    skipped += 1

                ing_str = r["ingest_time"]
                if ing_str:
                    try:
                        s_clean = str(ing_str).strip()
                        iso_s = s_clean[:-1] + "+00:00" if s_clean.endswith("Z") else s_clean
                        ing_dt = datetime.fromisoformat(iso_s)
                        if ing_dt.tzinfo is None:
                            ing_dt = ing_dt.replace(tzinfo=timezone.utc)
                        lat_ms = max(0.0, (now_dt - ing_dt).total_seconds() * 1000.0)
                        batch_latencies.append(lat_ms)
                    except Exception:
                        pass

            with state_lock:
                if metrics_state["first_event_wall"] is None:
                    metrics_state["first_event_wall"] = now_wall
                metrics_state["last_event_wall"] = now_wall
                metrics_state["total_events"] += len(rows)
                metrics_state["online_events"] += batch_online
                metrics_state["dedup_applied"] += applied
                metrics_state["dedup_skipped"] += skipped
                metrics_state["micro_batches"] += 1
                metrics_state["latencies_ms"].extend(batch_latencies)
                if sample_cust and metrics_state["sample_customer_id"] is None:
                    metrics_state["sample_customer_id"] = sample_cust

                tot = metrics_state["total_events"]
                onl = metrics_state["online_events"]
                active_span = max(
                    metrics_state["last_event_wall"] - metrics_state["first_event_wall"],
                    1.0,
                )
                eps_now = round(tot / active_span, 2)
                online_share_now = round(onl / max(tot, 1), 4)
                kpi_mapping = build_streaming_kpi_mapping(
                    events_per_sec=eps_now,
                    online_share=online_share_now,
                    total_events_processed=tot,
                    latencies_ms=metrics_state["latencies_ms"],
                    last_updated=now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                )

            redis_client.hset(kpi_key, mapping=kpi_mapping)
            print(
                f"[S1][Session/KPI batch={batch_id}] events={len(rows)} total={tot} "
                f"applied={applied} skipped={skipped} eps={eps_now}"
            )

        q_session = (
            parsed_session.writeStream.queryName("q3_redis_session_kpi")
            .outputMode("append")
            .option("checkpointLocation", str(io_paths["checkpoint_session"]))
            .trigger(processingTime=trigger_interval)
            .foreachBatch(_foreach_session_kpi_batch)
            .start()
        )

        print(
            f"[S1] Streaming queries started (topic={eff_topic}, bootstrap={eff_bootstrap}, "
            f"startingOffsets={starting_offsets}, max_duration={max_duration_sec}s, driver={eff_driver_mem})."
        )
        t_stream_start = time.perf_counter()
        while (time.perf_counter() - t_stream_start) < max_duration_sec:
            if not (q_bronze.isActive and q_trending.isActive and q_session.isActive):
                break
            time.sleep(1.0)

        print("[S1] Max duration reached. Stopping streaming queries gracefully...")
        for q in (q_bronze, q_trending, q_session):
            try:
                if q.isActive:
                    q.stop()
            except Exception as exc:
                print(f"[S1] Warning stopping query: {exc}")

        total_wall_sec = time.perf_counter() - t_stream_start
        bronze_rows_after = 0
        if io_paths["bronze_events_stream"].exists():
            try:
                bronze_rows_after = int(
                    spark.read.format("delta").load(str(io_paths["bronze_events_stream"])).count()
                )
            except Exception:
                bronze_rows_after = 0
        bronze_rows = max(0, bronze_rows_after - bronze_rows_before)

        # Verify Redis keys written by streaming
        trend_count = int(redis_client.zcard(trend_prefix))
        trend_version = redis_client.get(f"{trend_prefix}:version")
        kpi_hash = redis_client.hgetall(kpi_key)
        sample_cust_key = (
            "user:demo_smoke_stream:recent"
            if smoke_test
            else (
                f"user:{metrics_state['sample_customer_id']}:recent"
                if metrics_state["sample_customer_id"]
                else None
            )
        )
        sample_recent_len = int(redis_client.llen(sample_cust_key)) if sample_cust_key else 0

        redis_verified = {
            "trend_15m_key": trend_prefix,
            "trend_15m_cardinality": trend_count,
            "trend_15m_version": trend_version,
            "metrics_kpi_key": kpi_key,
            "metrics_kpi": kpi_hash,
            "sample_session_key": sample_cust_key,
            "sample_session_len": sample_recent_len,
            "redis_dbsize": int(redis_client.dbsize()),
        }

        # Active ingestion duration (between first and last processed micro-batch, or total wall)
        if (
            metrics_state["first_event_wall"] is not None
            and metrics_state["last_event_wall"] is not None
            and metrics_state["last_event_wall"] > metrics_state["first_event_wall"]
        ):
            eff_dur = metrics_state["last_event_wall"] - metrics_state["first_event_wall"]
        else:
            eff_dur = total_wall_sec

        summary = summarize_streaming_benchmark(
            latencies_ms=metrics_state["latencies_ms"],
            total_events=metrics_state["total_events"],
            duration_sec=eff_dur,
            online_events=metrics_state["online_events"],
            dedup_applied=metrics_state["dedup_applied"],
            dedup_skipped=metrics_state["dedup_skipped"],
            micro_batches=metrics_state["micro_batches"],
            trending_publishes=metrics_state["trending_publishes"],
            bronze_rows_written=bronze_rows,
            redis_keys_verified=redis_verified,
            hardware=collect_hardware_metadata(spark, eff_driver_mem),
            seed=seed,
            run_mode="smoke_test" if smoke_test else "full",
        )
        summary["wall_clock_sec"] = round(total_wall_sec, 3)

        merge_streaming_benchmark_json(io_paths["output_json"], summary)
        print(f"[S1] Saved streaming benchmark -> {io_paths['output_json']}")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return summary
    finally:
        spark.stop()
        try:
            redis_client.close()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Spark Structured Streaming Kafka -> Delta Bronze + Redis Sink (WP-5 Batch 5B)."
    )
    parser.add_argument("--max-duration-sec", type=int, default=75)
    parser.add_argument("--starting-offsets", type=str, default="latest", choices=["latest", "earliest"])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--driver-memory", type=str, default=None)
    parser.add_argument("--shuffle-partitions", type=int, default=None)
    parser.add_argument("--bootstrap-servers", type=str, default=None)
    parser.add_argument("--topic", type=str, default=None)
    parser.add_argument("--redis-host", type=str, default=os.getenv("REDIS_HOST", "localhost"))
    parser.add_argument("--redis-port", type=int, default=int(os.getenv("REDIS_PORT", "6379")))
    parser.add_argument("--reset-checkpoints", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    run_streaming_pipeline(
        max_duration_sec=args.max_duration_sec,
        starting_offsets=args.starting_offsets,
        smoke_test=args.smoke_test,
        driver_memory=args.driver_memory,
        shuffle_partitions=args.shuffle_partitions,
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        redis_host=args.redis_host,
        redis_port=args.redis_port,
        reset_checkpoints=args.reset_checkpoints,
        output_override=args.output,
    )


if __name__ == "__main__":
    main()
