"""Real-Time Event Ingestion (Redis idempotent fast-path + Kafka Producer) & Streaming KPI Service.

Implements Section 4.6 of `member2_wp6_backend_serving_brief.md` and `DATA_CONTRACTS.md` Sections 4-5.
"""

from __future__ import annotations

import os
from typing import Any

from spark_jobs.streaming.s1_stream_processor import record_session_event_idempotent
from src.contracts.schemas import EventType, FashionEvent
from src.streaming.event_simulator import build_fashion_event, serialize_event_json


def _decode_val(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _decode_hash(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    return {_decode_val(k): _decode_val(v) for k, v in raw.items()}


def _to_float_or_none(val: Any) -> float | None:
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_int_or_none(val: Any) -> int | None:
    if val is None or str(val).strip() == "":
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


class EventStreamingService:
    """Handles `/api/v1/events` (Redis idempotent fast-path + Kafka) and `/api/v1/metrics/streaming`."""

    def __init__(
        self,
        redis_client: Any | None = None,
        kafka_producer: Any | None = None,
        redis_host: str | None = None,
        redis_port: int | None = None,
        redis_db: int | None = None,
        kafka_bootstrap_servers: str | None = None,
        kafka_topic: str | None = None,
        enable_lazy_connect: bool = True,
    ) -> None:
        self.redis_host = redis_host or os.getenv("REDIS_HOST", "localhost")
        self.redis_port = int(redis_port or os.getenv("REDIS_PORT", "6379"))
        self.redis_db = int(redis_db if redis_db is not None else os.getenv("REDIS_DB", "0"))
        self.kafka_bootstrap_servers = kafka_bootstrap_servers or os.getenv(
            "KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"
        )
        self.kafka_topic = kafka_topic or os.getenv("KAFKA_TOPIC_EVENTS", "fashion-events")
        self.enable_lazy_connect = bool(enable_lazy_connect)

        self._redis_client: Any | None = redis_client
        self._kafka_producer: Any | None = kafka_producer
        self._redis_injected: bool = redis_client is not None
        self._kafka_injected: bool = kafka_producer is not None

    def get_redis(self) -> Any | None:
        if self._redis_client is not None:
            return self._redis_client
        if not self.enable_lazy_connect:
            return None
        try:
            import redis

            self._redis_client = redis.Redis(
                host=self.redis_host,
                port=self.redis_port,
                db=self.redis_db,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            return self._redis_client
        except Exception:
            return None

    def get_kafka_producer(self) -> Any | None:
        if self._kafka_producer is not None:
            return self._kafka_producer
        if not self.enable_lazy_connect:
            return None
        try:
            from kafka import KafkaProducer

            self._kafka_producer = KafkaProducer(
                bootstrap_servers=[s.strip() for s in self.kafka_bootstrap_servers.split(",") if s.strip()],
                request_timeout_ms=2000,
                max_block_ms=2000,
                retries=0,
            )
            return self._kafka_producer
        except Exception:
            return None

    def record_event(self, event: FashionEvent) -> dict[str, Any]:
        """Persist event idempotently to Redis fast-path and publish to Kafka with graceful degradation."""
        persisted_redis = False
        deduplicated_new = False

        r_client = self.get_redis()
        if r_client is not None:
            try:
                is_new = record_session_event_idempotent(
                    redis_client=r_client,
                    event_id=event.event_id,
                    customer_id=event.customer_id,
                    article_id=event.article_id,
                )
                persisted_redis = True
                deduplicated_new = bool(is_new)
            except Exception:
                persisted_redis = False
                deduplicated_new = False

        published_kafka = False
        producer = self.get_kafka_producer()
        if producer is not None:
            try:
                payload_bytes = serialize_event_json(event)
                key_bytes = event.customer_id.encode("utf-8")
                fut = producer.send(self.kafka_topic, key=key_bytes, value=payload_bytes)
                if hasattr(fut, "get"):
                    fut.get(timeout=2.0)
                published_kafka = True
            except Exception:
                published_kafka = False

        return {
            "status": "accepted",
            "event_id": event.event_id,
            "customer_id": event.customer_id,
            "article_id": event.article_id,
            "event_type": event.event_type,
            "persisted_redis": persisted_redis,
            "deduplicated_new": deduplicated_new,
            "published_kafka": published_kafka,
        }

    def emit_ui_event(
        self,
        customer_id: str,
        article_id: str | int,
        event_type: EventType,
        price: float = 0.0,
        sales_channel_id: int = 2,
        dwell_time_ms: int | None = None,
    ) -> dict[str, Any]:
        """Helper for OLTP router (`add_to_cart`, `purchase`) to emit validated `source='ui'` events."""
        event = build_fashion_event(
            customer_id=customer_id,
            article_id=article_id,
            price=max(0.0, float(price)),
            sales_channel_id=1 if int(sales_channel_id) == 1 else 2,
            event_type=event_type,
            source="ui",
            dwell_time_ms=dwell_time_ms,
        )
        return self.record_event(event)

    def get_streaming_metrics(
        self,
        catalog_store: Any | None = None,
        top_k: int = 15,
    ) -> dict[str, Any]:
        """Read live streaming KPIs and Top-15 `trend:15m` from Redis (never fabricates metrics)."""
        r_client = self.get_redis()
        if r_client is None:
            return {
                "status": "no_live_stream_yet",
                "redis_connected": False,
                "trend_version": None,
                "kpi": {},
                "trending_15m": [],
            }

        try:
            r_client.ping()
            raw_kpi = _decode_hash(r_client.hgetall("metrics:streaming:kpi") or {})
            raw_ver = r_client.get("trend:15m:version")
            trend_version = _decode_val(raw_ver) if raw_ver is not None else None
            raw_trend = r_client.zrevrange("trend:15m", 0, max(0, int(top_k) - 1), withscores=True) or []
        except Exception:
            return {
                "status": "no_live_stream_yet",
                "redis_connected": False,
                "trend_version": None,
                "kpi": {},
                "trending_15m": [],
            }

        kpi: dict[str, Any] = {}
        if raw_kpi:
            for float_k in ("events_per_sec", "online_share", "p50_latency_ms", "p95_latency_ms"):
                if float_k in raw_kpi:
                    val = _to_float_or_none(raw_kpi.get(float_k))
                    if val is not None:
                        kpi[float_k] = val
            if "total_events_processed" in raw_kpi:
                ival = _to_int_or_none(raw_kpi.get("total_events_processed"))
                if ival is not None:
                    kpi["total_events_processed"] = ival
            elif "total_events" in raw_kpi:
                ival = _to_int_or_none(raw_kpi.get("total_events"))
                if ival is not None:
                    kpi["total_events_processed"] = ival
            if "last_updated" in raw_kpi:
                kpi["last_updated"] = raw_kpi["last_updated"]
            for k, v in raw_kpi.items():
                if k not in kpi:
                    kpi[k] = v

        trending_15m: list[dict[str, Any]] = []
        for raw_aid, raw_score in raw_trend:
            aid = _decode_val(raw_aid)
            item = catalog_store.get_item(aid) if catalog_store is not None else None
            item = item or {}
            trending_15m.append(
                {
                    "article_id": aid,
                    "prod_name": str(item.get("prod_name", "")),
                    "detector_class": str(item.get("detector_class", "other")),
                    "colour_group_name": str(item.get("colour_group_name", "")),
                    "price": round(max(0.0, float(item.get("item_price", item.get("price", 0.0)))), 6),
                    "image_rel_path": str(item.get("image_rel_path", "")),
                    "trend_score": round(float(raw_score), 4),
                }
            )

        has_live_data = bool(kpi) or bool(trending_15m) or (trend_version is not None)
        return {
            "status": "live" if has_live_data else "no_live_stream_yet",
            "redis_connected": True,
            "trend_version": trend_version,
            "kpi": kpi,
            "trending_15m": trending_15m,
        }

    def sync_user_profile(
        self,
        customer_id: str,
        age: int | None = None,
        age_bucket: str | None = None,
    ) -> bool:
        """Best-effort sync of registered/logged-in user's age & age_bucket into Redis `user:{cid}:profile`."""
        r_client = self.get_redis()
        if r_client is None:
            return False
        mapping: dict[str, str] = {}
        if age is not None:
            mapping["age"] = str(int(age))
        if age_bucket:
            mapping["age_bucket"] = str(age_bucket)
        if not mapping:
            return False
        try:
            r_client.hset(f"user:{customer_id}:profile", mapping=mapping)
            return True
        except Exception:
            return False

    def check_redis_ready(self) -> dict[str, Any]:
        r_client = self.get_redis()
        if r_client is None:
            return {"status": "degraded", "detail": "redis client unavailable"}
        try:
            ok = bool(r_client.ping())
            return {"status": "ok" if ok else "error", "host": self.redis_host, "port": self.redis_port}
        except Exception as exc:
            return {"status": "error", "host": self.redis_host, "port": self.redis_port, "error": str(exc)}

    def check_kafka_ready(self) -> dict[str, Any]:
        producer = self.get_kafka_producer()
        if producer is None:
            return {
                "status": "degraded",
                "bootstrap_servers": self.kafka_bootstrap_servers,
                "topic": self.kafka_topic,
            }
        try:
            connected = bool(producer.bootstrap_connected()) if hasattr(producer, "bootstrap_connected") else True
            if not connected and not getattr(producer, "_closed", False):
                meta = getattr(producer, "_metadata", None)
                brokers = meta.brokers() if meta is not None and hasattr(meta, "brokers") else None
                if brokers:
                    connected = len(brokers) > 0
            return {
                "status": "ok" if connected else "degraded",
                "bootstrap_servers": self.kafka_bootstrap_servers,
                "topic": self.kafka_topic,
            }
        except Exception as exc:
            return {
                "status": "error",
                "bootstrap_servers": self.kafka_bootstrap_servers,
                "topic": self.kafka_topic,
                "error": str(exc),
            }

    def close(self) -> None:
        if self._kafka_producer is not None and not self._kafka_injected:
            try:
                self._kafka_producer.close(timeout=2)
            except Exception:
                pass
            self._kafka_producer = None
        if self._redis_client is not None and not self._redis_injected:
            try:
                self._redis_client.close()
            except Exception:
                pass
            self._redis_client = None
