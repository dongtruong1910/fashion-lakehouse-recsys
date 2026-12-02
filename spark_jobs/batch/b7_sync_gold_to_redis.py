"""Job B7: Sync Batch Gold & Active User Profiles -> Redis Online Feature Store (WP-5 Batch 5B).

Reads Delta Lake active Parquet files directly via PyArrow/Pandas (no JVM startup, < 15s) and writes
canonical Redis keys matching `docs/DATA_CONTRACTS.md` Section 4:
1. `pop:age:{age_bucket}` (`LIST`, Top-100 `article_id`, `target_week=104`)
2. `item:{article_id}:cooc_all` (`ZSET`, Top-20 `co_article_id: cosine_score`, `target_week=104`)
3. `item:{article_id}:cooc_outfit` (`ZSET`, Top-20 `co_article_id: cosine_score`, `target_week=104`)
4. `user:{customer_id}:profile` (`HASH` with `customer_idx`, `age`, `age_bucket`, `avg_price`, `online_ratio`
   for top `--max-users` active users in weeks 103/104).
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

import pandas as pd

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.streaming.s1_stream_processor import merge_streaming_benchmark_json
from src.recsys.build_candidate_features import read_delta_active_parquet
from src.utils.config import get_paths_config
from src.utils.id_utils import normalize_article_id, validate_customer_id

VALID_AGE_BUCKETS: tuple[str, ...] = ("16-22", "23-30", "31-45", "46+")


def resolve_gold_redis_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> dict[str, Any]:
    """Resolve Gold/Silver inputs, report path, and Redis key prefix for smoke vs full sync (A03)."""
    tables_dir = Path(paths["reports"]["tables_dir"])
    prod_report = tables_dir / "streaming_benchmark.json"
    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))

    io_base = {
        "gold_popularity_age": Path(paths["lakehouse"]["gold"]["popularity_age"]),
        "gold_cooccurrence_all": Path(paths["lakehouse"]["gold"]["cooccurrence_all"]),
        "gold_cooccurrence_outfit": Path(paths["lakehouse"]["gold"]["cooccurrence_outfit"]),
        "silver_customers": Path(paths["lakehouse"]["silver"]["customers"]),
        "silver_customer_mapping": Path(paths["lakehouse"]["silver"]["customer_mapping"]),
        "silver_transactions": Path(paths["lakehouse"]["silver"]["transactions"]),
    }

    if not smoke_test:
        out_json = Path(output_override) if output_override else prod_report
        return {
            **io_base,
            "key_prefix": "",
            "output_json": out_json,
        }

    smoke_report = smoke_base / "reports" / "streaming_benchmark_smoke.json"
    out_json = Path(output_override) if output_override else smoke_report
    if out_json.resolve() == prod_report.resolve() or out_json.resolve().parent == tables_dir.resolve():
        raise ValueError(
            f"Safety violation (A03): smoke Gold->Redis sync cannot overwrite production report '{out_json}'."
        )

    return {
        **io_base,
        "key_prefix": "smoke:",
        "output_json": out_json,
    }


def format_redis_key(base_key: str, key_prefix: str = "") -> str:
    """Prefix Redis key cleanly (empty prefix in production -> exact DATA_CONTRACTS.md Section 4 key)."""
    return f"{key_prefix}{base_key}" if key_prefix else base_key


def sync_popularity_age_to_redis(
    redis_client: Any,
    pop_age_df: pd.DataFrame,
    top_k: int = 100,
    key_prefix: str = "",
) -> dict[str, int]:
    """Write `pop:age:{age_bucket}` LIST keys (Top-100 `article_id`, index 0 = rank 1)."""
    counts: dict[str, int] = {}
    if pop_age_df.empty:
        return counts

    df = pop_age_df.copy()
    if "rank" in df.columns:
        df = df.sort_values(["age_bucket", "rank"], ascending=[True, True])
    elif "pop_score" in df.columns:
        df = df.sort_values(["age_bucket", "pop_score"], ascending=[True, False])

    pipe = redis_client.pipeline(transaction=False)
    for bucket, grp in df.groupby("age_bucket", sort=True):
        b_str = str(bucket).strip()
        items = [normalize_article_id(a) for a in grp["article_id"].head(top_k).tolist()]
        if not items:
            continue
        rkey = format_redis_key(f"pop:age:{b_str}", key_prefix)
        pipe.delete(rkey)
        pipe.rpush(rkey, *items)
        counts[b_str] = len(items)
    pipe.execute()
    return counts


def sync_cooccurrence_to_redis(
    redis_client: Any,
    cooc_df: pd.DataFrame,
    suffix: str,
    top_k: int = 20,
    batch_size: int = 1000,
    key_prefix: str = "",
) -> int:
    """Write `item:{article_id}:{suffix}` (`cooc_all` or `cooc_outfit`) ZSET keys in pipelined batches."""
    if cooc_df.empty:
        return 0

    df = cooc_df.copy()
    score_col = "cosine_score" if "cosine_score" in df.columns else "cooc_cnt"
    if "rank" in df.columns:
        df = df.sort_values(["article_id", "rank"], ascending=[True, True])
    else:
        df = df.sort_values(["article_id", score_col], ascending=[True, False])

    keys_written = 0
    pipe = redis_client.pipeline(transaction=False)
    pending = 0

    for aid, grp in df.groupby("article_id", sort=False):
        norm_aid = normalize_article_id(aid)
        sub = grp.head(top_k)
        mapping = {
            normalize_article_id(co_id): float(sc)
            for co_id, sc in zip(sub["co_article_id"].tolist(), sub[score_col].tolist())
        }
        if not mapping:
            continue
        rkey = format_redis_key(f"item:{norm_aid}:{suffix}", key_prefix)
        pipe.delete(rkey)
        pipe.zadd(rkey, mapping)
        keys_written += 1
        pending += 1
        if pending >= batch_size:
            pipe.execute()
            pipe = redis_client.pipeline(transaction=False)
            pending = 0

    if pending > 0:
        pipe.execute()
    return keys_written


def sync_user_profiles_to_redis(
    redis_client: Any,
    profiles_df: pd.DataFrame,
    batch_size: int = 1000,
    key_prefix: str = "",
) -> int:
    """Write `user:{customer_id}:profile` HASH keys matching DATA_CONTRACTS.md Section 4."""
    if profiles_df.empty:
        return 0

    keys_written = 0
    pipe = redis_client.pipeline(transaction=False)
    pending = 0

    for row in profiles_df.itertuples(index=False):
        cust_id = validate_customer_id(str(row.customer_id), allow_demo_id=True)
        rkey = format_redis_key(f"user:{cust_id}:profile", key_prefix)
        mapping = {
            "customer_idx": str(int(row.customer_idx)),
            "age": str(int(row.age)),
            "age_bucket": str(row.age_bucket),
            "avg_price": f"{float(row.avg_price):.6f}",
            "online_ratio": f"{float(row.online_ratio):.4f}",
        }
        pipe.hset(rkey, mapping=mapping)
        keys_written += 1
        pending += 1
        if pending >= batch_size:
            pipe.execute()
            pipe = redis_client.pipeline(transaction=False)
            pending = 0

    if pending > 0:
        pipe.execute()
    return keys_written


def build_active_user_profiles_df(
    silver_tx_path: Path,
    silver_customers_path: Path,
    silver_mapping_path: Path,
    active_weeks: tuple[int, ...] = (103, 104),
    max_users: int = 5000,
) -> pd.DataFrame:
    """Compute `(customer_id, customer_idx, age, age_bucket, avg_price, online_ratio)` for top active users."""
    tx_frames: list[pd.DataFrame] = []
    for w in active_weeks:
        df_w = read_delta_active_parquet(
            silver_tx_path,
            partition_filter={"week_num": int(w)},
            columns=["customer_idx", "price", "sales_channel_id"],
        )
        if not df_w.empty:
            tx_frames.append(df_w)

    if not tx_frames:
        return pd.DataFrame(
            columns=["customer_id", "customer_idx", "age", "age_bucket", "avg_price", "online_ratio"]
        )

    tx_all = pd.concat(tx_frames, ignore_index=True)
    tx_all["is_online"] = (tx_all["sales_channel_id"] == 2).astype("float32")
    user_agg = (
        tx_all.groupby("customer_idx", as_index=False)
        .agg(
            tx_cnt=("price", "size"),
            avg_price=("price", "mean"),
            online_ratio=("is_online", "mean"),
        )
        .sort_values(["tx_cnt", "customer_idx"], ascending=[False, True])
        .head(int(max_users))
        .reset_index(drop=True)
    )

    keep_idx = set(user_agg["customer_idx"].astype(int).tolist())
    cust_df = read_delta_active_parquet(
        silver_customers_path,
        columns=["customer_idx", "age", "age_bucket"],
    )
    cust_sub = cust_df[cust_df["customer_idx"].isin(keep_idx)].drop_duplicates(subset=["customer_idx"])

    map_df = read_delta_active_parquet(
        silver_mapping_path,
        columns=["customer_idx", "customer_id"],
    )
    map_sub = map_df[map_df["customer_idx"].isin(keep_idx)].drop_duplicates(subset=["customer_idx"])

    merged = (
        user_agg.merge(cust_sub, on="customer_idx", how="inner")
        .merge(map_sub, on="customer_idx", how="inner")
        .reset_index(drop=True)
    )
    return merged[["customer_id", "customer_idx", "age", "age_bucket", "avg_price", "online_ratio"]]


def run_sync_gold_to_redis(
    target_week: int = 104,
    max_users: int = 5000,
    batch_size: int = 1000,
    smoke_test: bool = False,
    redis_host: str | None = None,
    redis_port: int | None = None,
    redis_db: int = 0,
    output_override: str | None = None,
    redis_client: Any = None,
) -> dict[str, Any]:
    """Sync Gold popularity, co-occurrence (all & outfit), and active user profiles into Redis."""
    t_total = time.perf_counter()
    paths = get_paths_config()
    io_paths = resolve_gold_redis_paths(
        paths=paths,
        smoke_test=smoke_test,
        output_override=output_override,
    )
    key_prefix = str(io_paths["key_prefix"])

    if redis_client is None:
        import redis

        host = redis_host or os.environ.get("REDIS_HOST", "localhost")
        port = int(redis_port or os.environ.get("REDIS_PORT", "6379"))
        redis_client = redis.Redis(host=host, port=port, db=redis_db, decode_responses=True)
        redis_client.ping()

    # 1. pop:age:{age_bucket}
    t0 = time.perf_counter()
    pop_age_df = read_delta_active_parquet(
        io_paths["gold_popularity_age"],
        partition_filter={"target_week": int(target_week)},
        columns=["age_bucket", "article_id", "pop_score", "rank"],
    )
    pop_counts = sync_popularity_age_to_redis(
        redis_client, pop_age_df, top_k=100, key_prefix=key_prefix
    )
    t_pop = round(time.perf_counter() - t0, 3)

    # 2. item:{article_id}:cooc_all
    t0 = time.perf_counter()
    cooc_all_df = read_delta_active_parquet(
        io_paths["gold_cooccurrence_all"],
        partition_filter={"target_week": int(target_week)},
        columns=["article_id", "co_article_id", "cosine_score", "rank"],
    )
    if smoke_test and len(cooc_all_df) > 2000:
        cooc_all_df = cooc_all_df.head(2000)
    cooc_all_keys = sync_cooccurrence_to_redis(
        redis_client,
        cooc_all_df,
        suffix="cooc_all",
        top_k=20,
        batch_size=batch_size,
        key_prefix=key_prefix,
    )
    t_cooc_all = round(time.perf_counter() - t0, 3)

    # 3. item:{article_id}:cooc_outfit
    t0 = time.perf_counter()
    cooc_outfit_df = read_delta_active_parquet(
        io_paths["gold_cooccurrence_outfit"],
        partition_filter={"target_week": int(target_week)},
        columns=["article_id", "co_article_id", "cosine_score", "rank"],
    )
    if smoke_test and len(cooc_outfit_df) > 2000:
        cooc_outfit_df = cooc_outfit_df.head(2000)
    cooc_outfit_keys = sync_cooccurrence_to_redis(
        redis_client,
        cooc_outfit_df,
        suffix="cooc_outfit",
        top_k=20,
        batch_size=batch_size,
        key_prefix=key_prefix,
    )
    t_cooc_out = round(time.perf_counter() - t0, 3)

    # 4. user:{customer_id}:profile
    t0 = time.perf_counter()
    eff_max_users = min(max_users, 100) if smoke_test else max_users
    profiles_df = build_active_user_profiles_df(
        silver_tx_path=io_paths["silver_transactions"],
        silver_customers_path=io_paths["silver_customers"],
        silver_mapping_path=io_paths["silver_customer_mapping"],
        active_weeks=(103, 104),
        max_users=eff_max_users,
    )
    profile_keys = sync_user_profiles_to_redis(
        redis_client,
        profiles_df,
        batch_size=batch_size,
        key_prefix=key_prefix,
    )
    t_prof = round(time.perf_counter() - t0, 3)

    mem_info = redis_client.info("memory")
    used_mem_bytes = int(mem_info.get("used_memory", 0))
    dbsize = int(redis_client.dbsize())

    # Sample readback verification
    sample_pop = redis_client.lrange(format_redis_key("pop:age:23-30", key_prefix), 0, 2)
    sample_outfit_aid = (
        normalize_article_id(cooc_outfit_df["article_id"].iloc[0])
        if not cooc_outfit_df.empty
        else None
    )
    sample_outfit_vals = (
        redis_client.zrevrange(
            format_redis_key(f"item:{sample_outfit_aid}:cooc_outfit", key_prefix),
            0,
            2,
            withscores=True,
        )
        if sample_outfit_aid
        else []
    )

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_mode": "smoke_test" if smoke_test else "full",
        "target_week": int(target_week),
        "key_prefix": key_prefix,
        "pop_age_buckets": pop_counts,
        "pop_age_keys_synced": len(pop_counts),
        "cooc_all_keys_synced": int(cooc_all_keys),
        "cooc_outfit_keys_synced": int(cooc_outfit_keys),
        "user_profile_keys_synced": int(profile_keys),
        "total_keys_synced": int(len(pop_counts) + cooc_all_keys + cooc_outfit_keys + profile_keys),
        "redis_dbsize": dbsize,
        "redis_used_memory_mb": round(used_mem_bytes / (1024 * 1024), 2),
        "redis_used_memory_human": str(mem_info.get("used_memory_human", "")),
        "timings_sec": {
            "pop_age": t_pop,
            "cooc_all": t_cooc_all,
            "cooc_outfit": t_cooc_out,
            "user_profiles": t_prof,
            "total": round(time.perf_counter() - t_total, 3),
        },
        "sample_verification": {
            "pop_age_23_30_top3": sample_pop,
            "sample_cooc_outfit_article": sample_outfit_aid,
            "sample_cooc_outfit_top3": [
                {"article_id": str(a), "score": round(float(s), 6)} for a, s in sample_outfit_vals
            ],
        },
    }

    merge_streaming_benchmark_json(
        io_paths["output_json"],
        {"gold_to_redis_sync": result},
    )
    print(f"[B7-Redis] Synced {result['total_keys_synced']:,} keys in {result['timings_sec']['total']}s "
          f"(Redis RAM={result['redis_used_memory_mb']} MB, DBSIZE={dbsize:,}) -> {io_paths['output_json']}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync Batch Gold & User Profiles to Redis Online Feature Store (WP-5 Batch 5B)."
    )
    parser.add_argument("--target-week", type=int, default=104)
    parser.add_argument("--max-users", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--smoke-test", action="store_true", help="Write isolated `smoke:*` keys and smoke JSON")
    parser.add_argument("--redis-host", type=str, default=None)
    parser.add_argument("--redis-port", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    run_sync_gold_to_redis(
        target_week=args.target_week,
        max_users=args.max_users,
        batch_size=args.batch_size,
        smoke_test=args.smoke_test,
        redis_host=args.redis_host,
        redis_port=args.redis_port,
        output_override=args.output,
    )


if __name__ == "__main__":
    main()
