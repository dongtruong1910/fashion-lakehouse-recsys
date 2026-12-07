"""Offline unit tests for WP-5 Batch 5B (Kafka Simulator, Spark Streaming, JDBC, Gold->Redis).

Runs completely offline (no Docker required) in < 20s.
"""

from __future__ import annotations

from dataclasses import fields
import json
import math
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from spark_jobs.batch.b6_jdbc_postgres_to_bronze import (
    POSTGRES_OLTP_TABLES,
    resolve_jdbc_bronze_paths,
)
from spark_jobs.batch.b7_sync_gold_to_redis import (
    resolve_gold_redis_paths,
    sync_cooccurrence_to_redis,
    sync_popularity_age_to_redis,
    sync_user_profiles_to_redis,
)
from spark_jobs.spark_session import build_spark_session
from spark_jobs.streaming.s1_stream_processor import (
    build_parsed_events_df,
    build_streaming_kpi_mapping,
    compute_event_weight_expr,
    get_kafka_event_spark_schema,
    publish_trending_window_snapshot,
    record_session_event_idempotent,
    resolve_streaming_paths,
    summarize_streaming_benchmark,
)
from src.contracts.schemas import FashionEvent
from src.streaming.event_simulator import (
    build_fashion_event,
    build_kafka_key_and_value,
    serialize_event_json,
)
from src.utils.config import get_paths_config, get_spark_config


class _FakeRedisPipeline:
    def __init__(self, redis_store: _FakeRedisClient) -> None:
        self.store = redis_store
        self.ops: list[tuple] = []

    def delete(self, key: str) -> None:
        self.ops.append(("delete", key))

    def lpush(self, key: str, value: str) -> None:
        self.ops.append(("lpush", key, value))

    def rpush(self, key: str, *values: str) -> None:
        self.ops.append(("rpush", key, values))

    def ltrim(self, key: str, start: int, end: int) -> None:
        self.ops.append(("ltrim", key, start, end))

    def expire(self, key: str, ttl: int) -> None:
        self.ops.append(("expire", key, ttl))

    def zadd(self, key: str, mapping: dict[str, float]) -> None:
        self.ops.append(("zadd", key, dict(mapping)))

    def hset(self, key: str, mapping: dict[str, str]) -> None:
        self.ops.append(("hset", key, dict(mapping)))

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.ops.append(("set", key, value))

    def execute(self) -> list:
        for op in self.ops:
            kind = op[0]
            if kind == "delete":
                k = op[1]
                self.store.lists.pop(k, None)
                self.store.zsets.pop(k, None)
                self.store.hashes.pop(k, None)
                self.store.strings.pop(k, None)
            elif kind == "lpush":
                self.store.lists.setdefault(op[1], []).insert(0, op[2])
            elif kind == "rpush":
                self.store.lists.setdefault(op[1], []).extend(list(op[2]))
            elif kind == "ltrim":
                self.store.lists[op[1]] = self.store.lists.get(op[1], [])[op[2] : op[3] + 1]
            elif kind == "zadd":
                self.store.zsets.setdefault(op[1], {}).update(op[2])
            elif kind == "hset":
                self.store.hashes.setdefault(op[1], {}).update(op[2])
            elif kind == "set":
                self.store.strings[op[1]] = op[2]
        self.ops.clear()
        return []


class _FakeRedisClient:
    def __init__(self) -> None:
        self.seen: set[str] = set()
        self.lists: dict[str, list[str]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.strings: dict[str, str] = {}

    def set(self, key: str, value: str, nx: bool = False, ex: int = 0) -> bool:
        if nx and key in self.seen:
            return False
        self.seen.add(key)
        self.strings[key] = value
        return True

    def pipeline(self, transaction: bool = True) -> _FakeRedisPipeline:
        return _FakeRedisPipeline(self)


class TestWP5Batch5BNonSpark(unittest.TestCase):
    def test_kafka_schema_matches_fashion_event_11_fields(self) -> None:
        spark_schema = get_kafka_event_spark_schema()
        spark_field_names = [f.name for f in spark_schema.fields]
        contract_field_names = [f.name for f in fields(FashionEvent)]

        self.assertEqual(len(spark_field_names), 11)
        self.assertEqual(spark_field_names, contract_field_names)
        self.assertIn("dwell_time_ms", spark_field_names)

    def test_simulator_event_partition_key_and_json_roundtrip(self) -> None:
        hex64 = "000058a12d5b43e67d225668fa1f8d618c13dc232df0cad8ffe7ad4a1091e318"
        ev = build_fashion_event(
            customer_id=hex64,
            article_id=108775015,
            date_str="2020-09-18",
            price=0.0169,
            sales_channel_id=2,
            event_type="purchase",
            source="replay",
            dwell_time_ms=9999,  # Must be forced to None for replay events
        )
        key_bytes, val_bytes = build_kafka_key_and_value(ev)
        self.assertEqual(key_bytes, hex64.encode("utf-8"))
        self.assertEqual(val_bytes, serialize_event_json(ev))

        decoded = json.loads(val_bytes.decode("utf-8"))
        roundtrip = FashionEvent(**decoded)
        self.assertEqual(roundtrip.article_id, "0108775015")
        self.assertEqual(len(roundtrip.article_id), 10)
        self.assertIsNone(roundtrip.dwell_time_ms)
        self.assertEqual(roundtrip.original_t_dat, "2020-09-18")
        self.assertEqual(roundtrip.source, "replay")

    def test_redis_idempotent_dedup_and_trending_replace(self) -> None:
        fake_r = _FakeRedisClient()
        ev_id = "550e8400-e29b-41d4-a716-446655440001"
        cust_id = "000058a12d5b43e67d225668fa1f8d618c13dc232df0cad8ffe7ad4a1091e318"

        # Send same event_id 3 times -> must LPUSH exactly once!
        r1 = record_session_event_idempotent(fake_r, ev_id, cust_id, 108775015)
        r2 = record_session_event_idempotent(fake_r, ev_id, cust_id, 108775015)
        r3 = record_session_event_idempotent(fake_r, ev_id, cust_id, 108775015)

        self.assertTrue(r1)
        self.assertFalse(r2)
        self.assertFalse(r3)
        self.assertEqual(fake_r.lists[f"user:{cust_id}:recent"], ["0108775015"])

        # Trending snapshot: must keep ONLY max(window_end) and atomically replace scores
        rows = [
            {
                "window_end": "2026-12-02T10:00:00Z",
                "article_id": "0108775015",
                "detector_class": "top",
                "score": 99.0,
            },
            {
                "window_end": "2026-12-02T10:01:00Z",
                "article_id": "0706016001",
                "detector_class": "pants",
                "score": 12.5,
            },
        ]
        pub = publish_trending_window_snapshot(fake_r, rows, key_prefix="trend:15m")
        self.assertEqual(pub["published_window_end"], "2026-12-02T10:01:00Z")
        self.assertEqual(pub["num_items"], 1)
        self.assertEqual(fake_r.zsets["trend:15m"], {"0706016001": 12.5})
        self.assertEqual(fake_r.zsets["trend:15m:pants"], {"0706016001": 12.5})
        self.assertEqual(fake_r.strings["trend:15m:version"], "2026-12-02T10:01:00Z")

    def test_jdbc_and_redis_sync_smoke_isolation(self) -> None:
        paths = get_paths_config()
        spark_cfg = get_spark_config()

        # Streaming path isolation
        st_full = resolve_streaming_paths(paths, spark_cfg, smoke_test=False)
        st_smoke = resolve_streaming_paths(paths, spark_cfg, smoke_test=True)
        self.assertIn("lakehouse_smoke", str(st_smoke["bronze_events_stream"]).replace("\\", "/"))
        with self.assertRaises(ValueError):
            resolve_streaming_paths(paths, spark_cfg, smoke_test=True, output_override=str(st_full["output_json"]))

        # JDBC path isolation
        jdbc_full = resolve_jdbc_bronze_paths(paths, smoke_test=False)
        jdbc_smoke = resolve_jdbc_bronze_paths(paths, smoke_test=True)
        self.assertEqual(tuple(jdbc_smoke["bronze_tables"].keys()), POSTGRES_OLTP_TABLES)
        for tbl in POSTGRES_OLTP_TABLES:
            self.assertIn("lakehouse_smoke", str(jdbc_smoke["bronze_tables"][tbl]).replace("\\", "/"))
            self.assertNotEqual(
                jdbc_smoke["bronze_tables"][tbl].resolve(),
                jdbc_full["bronze_tables"][tbl].resolve(),
            )
        with self.assertRaises(ValueError):
            resolve_jdbc_bronze_paths(paths, smoke_test=True, output_override=str(jdbc_full["output_json"]))

        # Gold->Redis path isolation & DATA_CONTRACTS Section 4 key formats
        gr_full = resolve_gold_redis_paths(paths, smoke_test=False)
        gr_smoke = resolve_gold_redis_paths(paths, smoke_test=True)
        self.assertEqual(gr_full["key_prefix"], "")
        self.assertEqual(gr_smoke["key_prefix"], "smoke:")
        with self.assertRaises(ValueError):
            resolve_gold_redis_paths(paths, smoke_test=True, output_override=str(gr_full["output_json"]))

        fake_r = _FakeRedisClient()
        hex64 = "000058a12d5b43e67d225668fa1f8d618c13dc232df0cad8ffe7ad4a1091e318"
        pop_df = pd.DataFrame(
            [
                {"age_bucket": "23-30", "article_id": "108775015", "pop_score": 5.0, "rank": 1},
                {"age_bucket": "23-30", "article_id": "706016001", "pop_score": 4.0, "rank": 2},
            ]
        )
        cooc_df = pd.DataFrame(
            [{"article_id": "108775015", "co_article_id": "706016001", "cosine_score": 0.42, "rank": 1}]
        )
        prof_df = pd.DataFrame(
            [
                {
                    "customer_id": hex64,
                    "customer_idx": 42105,
                    "age": 24,
                    "age_bucket": "23-30",
                    "avg_price": 0.028,
                    "online_ratio": 0.85,
                }
            ]
        )
        sync_popularity_age_to_redis(fake_r, pop_df, top_k=100, key_prefix="")
        sync_cooccurrence_to_redis(fake_r, cooc_df, suffix="cooc_all", top_k=20, key_prefix="")
        sync_cooccurrence_to_redis(fake_r, cooc_df, suffix="cooc_outfit", top_k=20, key_prefix="")
        sync_user_profiles_to_redis(fake_r, prof_df, key_prefix="")

        self.assertEqual(fake_r.lists["pop:age:23-30"], ["0108775015", "0706016001"])
        self.assertEqual(fake_r.zsets["item:0108775015:cooc_all"], {"0706016001": 0.42})
        self.assertEqual(fake_r.zsets["item:0108775015:cooc_outfit"], {"0706016001": 0.42})
        self.assertEqual(fake_r.hashes[f"user:{hex64}:profile"]["customer_idx"], "42105")
        self.assertEqual(fake_r.hashes[f"user:{hex64}:profile"]["age_bucket"], "23-30")

    def test_streaming_benchmark_schema_no_nan(self) -> None:
        # Empty + dirty latencies must still yield finite metrics (0 NaN/Inf)
        s_empty = summarize_streaming_benchmark([], total_events=0, duration_sec=0.0)
        for k in ("throughput_eps", "latency_p50_ms", "latency_p95_ms", "latency_mean_ms"):
            self.assertTrue(math.isfinite(float(s_empty[k])))
            self.assertEqual(float(s_empty[k]), 0.0)

        s_valid = summarize_streaming_benchmark(
            [100.0, 200.0, 300.0, 400.0, 1000.0, float("nan"), float("inf")],
            total_events=500,
            duration_sec=10.0,
            online_events=350,
        )
        self.assertEqual(s_valid["throughput_eps"], 50.0)
        self.assertEqual(s_valid["online_share"], 0.7)
        self.assertEqual(s_valid["latency_p50_ms"], 300.0)
        self.assertGreater(s_valid["latency_p95_ms"], s_valid["latency_p50_ms"])
        for k in ("throughput_eps", "latency_p50_ms", "latency_p95_ms", "latency_mean_ms", "latency_max_ms"):
            self.assertTrue(math.isfinite(float(s_valid[k])))

        kpi_map = build_streaming_kpi_mapping(
            events_per_sec=48.25,
            online_share=0.72,
            total_events_processed=2400,
            latencies_ms=[100.0, 200.0, 500.0, float("nan")],
            last_updated="2026-12-07T14:00:00Z",
        )
        for required_field in (
            "events_per_sec",
            "online_share",
            "total_events_processed",
            "total_events",
            "p50_latency_ms",
            "p95_latency_ms",
            "last_updated",
        ):
            self.assertIn(required_field, kpi_map)
        self.assertEqual(kpi_map["total_events_processed"], "2400")
        self.assertEqual(kpi_map["p50_latency_ms"], "200.0")


class TestWP5Batch5BSparkMini(unittest.TestCase):
    spark = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.spark = build_spark_session(
            app_name="Test_WP5_Batch5B_Mini",
            driver_memory="2g",
            extra_conf={"spark.sql.shuffle.partitions": "4"},
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.spark is not None:
            cls.spark.stop()
            cls.spark = None

    def test_event_weight_expression_values(self) -> None:
        rows = [
            ("view", None),          # 1.0
            ("view", 3000),          # 1.0 (< 5000ms -> no bonus)
            ("click", 15000),        # 2.0 + 15000/15000 = 3.0
            ("click", 60000),        # 2.0 + min(4.0, 2.0) = 4.0
            ("add_to_cart", None),   # 4.0
            ("purchase", None),      # 6.0
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            p = str(Path(tmpdir) / "ev.parquet")
            pd.DataFrame(rows, columns=["event_type", "dwell_time_ms"]).to_parquet(p, index=False)
            df = self.spark.read.parquet(p).withColumn("weight", compute_event_weight_expr())
            weights = [float(r["weight"]) for r in df.collect()]

        expected = [1.0, 1.0, 3.0, 4.0, 4.0, 6.0]
        for got, exp in zip(weights, expected):
            self.assertAlmostEqual(got, exp, places=5)

    def test_build_parsed_events_df_filters_poison_pills_and_pads_article_id(self) -> None:
        valid_ev = json.dumps(
            {
                "event_id": "ev-1",
                "event_time": "2026-12-07T10:00:00Z",
                "ingest_time": "2026-12-07T10:00:01Z",
                "customer_id": "demo_user_01",
                "article_id": "108775015",
                "event_type": "click",
                "source": "ui",
                "price": 0.02,
                "sales_channel_id": 2,
                "original_t_dat": None,
                "dwell_time_ms": 15000,
            }
        )
        bad_article_ev = json.dumps(
            {
                "event_id": "ev-2",
                "event_time": "2026-12-07T10:00:00Z",
                "ingest_time": "2026-12-07T10:00:01Z",
                "customer_id": "demo_user_01",
                "article_id": "abc_invalid",
                "event_type": "view",
                "source": "ui",
                "price": 0.02,
                "sales_channel_id": 2,
                "original_t_dat": None,
                "dwell_time_ms": None,
            }
        )
        null_cust_ev = json.dumps(
            {
                "event_id": "ev-3",
                "event_time": "2026-12-07T10:00:00Z",
                "ingest_time": "2026-12-07T10:00:01Z",
                "customer_id": None,
                "article_id": "0108775015",
                "event_type": "view",
                "source": "ui",
                "price": 0.02,
                "sales_channel_id": 2,
                "original_t_dat": None,
                "dwell_time_ms": None,
            }
        )
        zero_article_ev = json.dumps(
            {
                "event_id": "ev-4",
                "event_time": "2026-12-07T10:00:00Z",
                "ingest_time": "2026-12-07T10:00:01Z",
                "customer_id": "demo_user_01",
                "article_id": "0000000000",
                "event_type": "view",
                "source": "ui",
                "price": 0.02,
                "sales_channel_id": 2,
                "original_t_dat": None,
                "dwell_time_ms": None,
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = str(Path(tmpdir) / "kafka_raw.parquet")
            pd.DataFrame(
                [{"value": valid_ev}, {"value": bad_article_ev}, {"value": null_cust_ev}, {"value": zero_article_ev}]
            ).to_parquet(p, index=False)
            parsed = build_parsed_events_df(self.spark.read.parquet(p)).collect()
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["article_id"], "0108775015")
        self.assertAlmostEqual(float(parsed[0]["event_weight"]), 3.0, places=5)


if __name__ == "__main__":
    unittest.main()
