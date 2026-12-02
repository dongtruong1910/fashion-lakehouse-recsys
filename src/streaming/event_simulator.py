"""Kafka Event Simulator replaying validation-week transactions with unified UTC streaming clock.

Note (Section 7.3 of Plan v2/v3 & DATA_CONTRACTS.md Section 5):
- Preserves `build_fashion_event()` and `serialize_event_json()` backwards-compatibly.
- Partition key is `customer_id.encode("utf-8")` so all events of a customer land on the same partition.
- Replay events emit `source="replay"`, `event_type="purchase"`, `dwell_time_ms=None`,
  `event_time=now_utc`, and `original_t_dat=str(t_dat)`.
- Optional `--inject-ui-events-ratio` mixes realistic `source="ui"` events (`view`, `click` with
  `dwell_time_ms`, `add_to_cart`) to exercise behavioral weighting in Spark Structured Streaming.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence
import uuid

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.contracts.schemas import EventSource, EventType, FashionEvent
from src.utils.config import get_paths_config
from src.utils.id_utils import normalize_article_id, validate_customer_id
from src.utils.seed import seed_everything


def build_fashion_event(
    customer_id: str,
    article_id: str | int,
    date_str: str = "2020-09-18",
    price: float = 0.025,
    sales_channel_id: int = 2,
    event_type: EventType = "purchase",
    source: EventSource = "replay",
    use_historical_event_time: bool = False,
    dwell_time_ms: int | None = None,
) -> FashionEvent:
    """Create a validated FashionEvent instance with unified streaming clock (Finding A08).

    By default (`use_historical_event_time=False`), both `replay` and `ui` events use the active
    UTC streaming clock for `event_time` while preserving `original_t_dat=date_str` on replay events,
    preventing 2026 UI events from advancing the Spark watermark and dropping 2020 replay events.
    """
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now_dt.microsecond // 1000:03d}Z"
    if source == "replay" and use_historical_event_time:
        hh = random.randint(0, 23)
        mm = random.randint(0, 59)
        ss = random.randint(0, 59)
        ev_time = f"{date_str}T{hh:02d}:{mm:02d}:{ss:02d}Z"
    else:
        ev_time = now_iso

    return FashionEvent(
        event_id=str(uuid.uuid4()),
        event_time=ev_time,
        ingest_time=now_iso,
        customer_id=customer_id,
        article_id=normalize_article_id(article_id),
        event_type=event_type,
        source=source,
        price=price,
        sales_channel_id=1 if sales_channel_id == 1 else 2,
        original_t_dat=date_str if source == "replay" else None,
        dwell_time_ms=dwell_time_ms if source == "ui" else None,
    )


def serialize_event_json(event: FashionEvent) -> bytes:
    """Serialize a FashionEvent to UTF-8 JSON bytes for Kafka producer."""
    return json.dumps(event.model_dump(), ensure_ascii=False).encode("utf-8")


def build_kafka_key_and_value(event: FashionEvent) -> tuple[bytes, bytes]:
    """Return `(partition_key_bytes, json_value_bytes)` conforming to DATA_CONTRACTS.md Section 5."""
    key_bytes = validate_customer_id(event.customer_id, allow_demo_id=True).encode("utf-8")
    return key_bytes, serialize_event_json(event)


def load_replay_sample_events(
    silver_tx_path: str | Path,
    silver_mapping_path: str | Path,
    week_num: int = 104,
    limit: int = 5000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load real H&M transactions from Delta Silver via PyArrow and join `customer_idx -> customer_id`."""
    from src.recsys.build_candidate_features import read_delta_active_parquet

    tx_df = read_delta_active_parquet(
        silver_tx_path,
        partition_filter={"week_num": int(week_num)},
        columns=["customer_idx", "article_id", "price", "sales_channel_id", "t_dat"],
    )
    if tx_df.empty:
        raise ValueError(f"No transactions found in '{silver_tx_path}' for week_num={week_num}.")

    if limit > 0 and len(tx_df) > limit:
        tx_df = tx_df.sample(n=int(limit), random_state=seed).reset_index(drop=True)
    else:
        tx_df = tx_df.reset_index(drop=True)

    map_df = read_delta_active_parquet(
        silver_mapping_path,
        columns=["customer_idx", "customer_id"],
    )
    if map_df.empty:
        raise ValueError(f"Customer mapping table '{silver_mapping_path}' is empty.")

    needed_idx = set(tx_df["customer_idx"].astype(int).tolist())
    map_sub = map_df[map_df["customer_idx"].isin(needed_idx)][["customer_idx", "customer_id"]].drop_duplicates(
        subset=["customer_idx"]
    )
    merged = tx_df.merge(map_sub, on="customer_idx", how="inner")
    if merged.empty:
        raise ValueError("Join between silver/transactions and silver/customer_mapping yielded 0 rows.")

    records: list[dict[str, Any]] = []
    for row in merged.itertuples(index=False):
        t_dat_val = row.t_dat
        t_dat_str = t_dat_val.isoformat()[:10] if hasattr(t_dat_val, "isoformat") else str(t_dat_val)[:10]
        records.append(
            {
                "customer_id": str(row.customer_id).strip(),
                "article_id": normalize_article_id(row.article_id),
                "price": float(row.price) if row.price is not None else 0.0,
                "sales_channel_id": 1 if int(row.sales_channel_id) == 1 else 2,
                "t_dat": t_dat_str,
            }
        )
    return records


class KafkaEventReplayProducer:
    """Rate-controlled Kafka producer replaying FashionEvent records to `fashion-events`."""

    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        topic: str = "fashion-events",
        producer: Any = None,
        seed: int = 42,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self._rng = random.Random(seed)
        self._own_producer = producer is None
        if producer is not None:
            self._producer = producer
        else:
            from kafka import KafkaProducer

            self._producer = KafkaProducer(
                bootstrap_servers=bootstrap_servers,
                acks=1,
                linger_ms=10,
                retries=3,
                request_timeout_ms=15000,
            )

    def build_event_from_record(
        self,
        record: dict[str, Any],
        inject_ui_events_ratio: float = 0.0,
    ) -> FashionEvent:
        """Convert a replay record into a validated replay or synthetic UI FashionEvent."""
        if inject_ui_events_ratio > 0.0 and self._rng.random() < inject_ui_events_ratio:
            ui_type: EventType = self._rng.choice(["view", "click", "add_to_cart"])
            dwell: int | None = None
            if ui_type in ("view", "click"):
                dwell = self._rng.randint(5500, 28000)
            return build_fashion_event(
                customer_id=record["customer_id"],
                article_id=record["article_id"],
                date_str=record["t_dat"],
                price=float(record["price"]),
                sales_channel_id=2,
                event_type=ui_type,
                source="ui",
                dwell_time_ms=dwell,
            )

        return build_fashion_event(
            customer_id=record["customer_id"],
            article_id=record["article_id"],
            date_str=record["t_dat"],
            price=float(record["price"]),
            sales_channel_id=int(record["sales_channel_id"]),
            event_type="purchase",
            source="replay",
            dwell_time_ms=None,
        )

    def stream_records(
        self,
        records: Sequence[dict[str, Any]],
        rate: float = 50.0,
        duration_sec: float = 45.0,
        inject_ui_events_ratio: float = 0.0,
    ) -> dict[str, Any]:
        """Publish records at approximately `rate` events/sec for `duration_sec` seconds."""
        if not records:
            raise ValueError("Cannot stream from an empty records list.")
        if rate <= 0:
            raise ValueError(f"rate must be > 0, got {rate}.")
        if duration_sec <= 0:
            raise ValueError(f"duration_sec must be > 0, got {duration_sec}.")

        target_events = max(1, int(round(rate * duration_sec)))
        interval = 1.0 / float(rate)
        t_start = time.perf_counter()
        deadline = t_start + float(duration_sec)

        total_sent = 0
        replay_sent = 0
        ui_sent = 0
        n_rec = len(records)

        for idx in range(target_events):
            now = time.perf_counter()
            if now >= deadline:
                break

            rec = records[idx % n_rec]
            ev = self.build_event_from_record(rec, inject_ui_events_ratio=inject_ui_events_ratio)
            key_bytes, val_bytes = build_kafka_key_and_value(ev)
            self._producer.send(self.topic, key=key_bytes, value=val_bytes)

            total_sent += 1
            if ev.source == "ui":
                ui_sent += 1
            else:
                replay_sent += 1

            next_slot = t_start + (idx + 1) * interval
            sleep_for = next_slot - time.perf_counter()
            if sleep_for > 0:
                time.sleep(min(sleep_for, max(0.0, deadline - time.perf_counter())))

        self._producer.flush(timeout=10)
        elapsed = round(max(time.perf_counter() - t_start, 1e-6), 4)
        return {
            "topic": self.topic,
            "bootstrap_servers": self.bootstrap_servers,
            "target_rate_eps": float(rate),
            "duration_sec": elapsed,
            "total_sent": total_sent,
            "replay_sent": replay_sent,
            "ui_sent": ui_sent,
            "actual_rate_eps": round(total_sent / elapsed, 2),
        }

    def close(self) -> None:
        if self._own_producer and self._producer is not None:
            self._producer.close(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kafka FashionEvent replay simulator (WP-5 Batch 5B).")
    parser.add_argument("--rate", type=float, default=50.0, help="Target events per second")
    parser.add_argument("--duration", type=float, default=45.0, help="Streaming duration in seconds")
    parser.add_argument("--smoke-test", action="store_true", help="Load a small sample (limit=200) for smoke testing")
    parser.add_argument("--bootstrap-servers", type=str, default="localhost:9092")
    parser.add_argument("--topic", type=str, default="fashion-events")
    parser.add_argument("--week-num", type=int, default=104)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--inject-ui-events-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    paths = get_paths_config()
    eff_limit = min(args.limit, 200) if args.smoke_test else args.limit
    eff_duration = min(args.duration, 10.0) if args.smoke_test else args.duration

    records = load_replay_sample_events(
        silver_tx_path=paths["lakehouse"]["silver"]["transactions"],
        silver_mapping_path=paths["lakehouse"]["silver"]["customer_mapping"],
        week_num=args.week_num,
        limit=eff_limit,
        seed=args.seed,
    )
    print(
        f"[Simulator] Loaded {len(records)} replay records (week={args.week_num}). "
        f"Sending to {args.bootstrap_servers} topic='{args.topic}' at {args.rate} eps for {eff_duration}s "
        f"(ui_ratio={args.inject_ui_events_ratio})..."
    )

    producer = KafkaEventReplayProducer(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        seed=args.seed,
    )
    try:
        stats = producer.stream_records(
            records=records,
            rate=args.rate,
            duration_sec=eff_duration,
            inject_ui_events_ratio=args.inject_ui_events_ratio,
        )
        print(f"[Simulator] Completed: {json.dumps(stats)}")
    finally:
        producer.close()


if __name__ == "__main__":
    main()
