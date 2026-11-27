"""L0 & L1 Heuristic Recommendation Baselines and Candidate Merging Logic."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
import math

import numpy as np
import pandas as pd

from src.utils.id_utils import hm_week_num_to_date_range, validate_no_temporal_leakage


def merge_candidate_sources(
    repurchase_items: Sequence[str],
    cooccurrence_items: Sequence[str],
    age_popular_items: Sequence[str],
    als_items: Sequence[str] = (),
    twotower_items: Sequence[str] = (),
    max_candidates: int = 100,
) -> list[dict[str, int | str]]:
    """Merge multi-source candidate lists for a user while tracking per-source ranks and source count.

    Preserves priority order and deduplicates `article_id` across all 5 candidate generators.
    """
    source_maps = {
        "src_repurchase_rank": {item: r for r, item in enumerate(repurchase_items, start=1)},
        "src_cooc_rank": {item: r for r, item in enumerate(cooccurrence_items, start=1)},
        "src_age_pop_rank": {item: r for r, item in enumerate(age_popular_items, start=1)},
        "src_als_rank": {item: r for r, item in enumerate(als_items, start=1)},
        "src_twotower_rank": {item: r for r, item in enumerate(twotower_items, start=1)},
    }

    ordered_unique: list[str] = []
    seen: set[str] = set()
    for seq in (
        repurchase_items,
        cooccurrence_items,
        twotower_items,
        als_items,
        age_popular_items,
    ):
        for item in seq:
            if item not in seen:
                seen.add(item)
                ordered_unique.append(item)
                if len(ordered_unique) >= max_candidates:
                    break
        if len(ordered_unique) >= max_candidates:
            break

    rows: list[dict[str, int | str]] = []
    for item in ordered_unique:
        src_count = 0
        row: dict[str, int | str] = {"article_id": item}
        for col_name, rank_map in source_maps.items():
            if item in rank_map:
                row[col_name] = rank_map[item]
                src_count += 1
            else:
                row[col_name] = 999
        row["src_count"] = src_count
        rows.append(row)
    return rows


def merge_candidate_sources_balanced(
    repurchase_items: Sequence[str],
    cooccurrence_items: Sequence[str],
    als_items: Sequence[str],
    age_popular_items: Sequence[str],
    global_popular_items: Sequence[str] = (),
    twotower_items: Sequence[str] = (),
    max_candidates: int = 100,
    quotas: Mapping[str, int] | None = None,
) -> list[dict[str, int | str]]:
    """Merge multi-source candidates using diversity quotas in Round 1 and backfill in Round 2.

    Prevents any single generator (such as co-occurrence) from exhausting all 100 slots while
    recording exact per-source ranks (over full source lists, 999 if absent) and `src_count`.
    """
    source_maps = {
        "src_repurchase_rank": {item: r for r, item in enumerate(repurchase_items, start=1)},
        "src_cooc_rank": {item: r for r, item in enumerate(cooccurrence_items, start=1)},
        "src_age_pop_rank": {item: r for r, item in enumerate(age_popular_items, start=1)},
        "src_als_rank": {item: r for r, item in enumerate(als_items, start=1)},
        "src_twotower_rank": {item: r for r, item in enumerate(twotower_items, start=1)},
    }

    q = {
        "repurchase": 25,
        "cooccurrence": 30,
        "als": 30,
        "age_pop": 35,
    }
    if quotas:
        q.update({str(k): int(v) for k, v in quotas.items()})

    ordered_unique: list[str] = []
    seen: set[str] = set()

    # Round 1: Quota-capped sampling across core generators
    for seq, quota in (
        (repurchase_items, q["repurchase"]),
        (cooccurrence_items, q["cooccurrence"]),
        (als_items, q["als"]),
        (age_popular_items, q["age_pop"]),
    ):
        taken = 0
        for item in seq:
            if taken >= quota or len(ordered_unique) >= max_candidates:
                break
            if item not in seen:
                seen.add(item)
                ordered_unique.append(item)
                taken += 1

    # Round 2: Backfill up to `max_candidates` without duplicates
    if len(ordered_unique) < max_candidates:
        for seq in (
            als_items,
            cooccurrence_items,
            age_popular_items,
            global_popular_items,
            repurchase_items,
            twotower_items,
        ):
            for item in seq:
                if len(ordered_unique) >= max_candidates:
                    break
                if item not in seen:
                    seen.add(item)
                    ordered_unique.append(item)
            if len(ordered_unique) >= max_candidates:
                break

    rows: list[dict[str, int | str]] = []
    for item in ordered_unique:
        src_count = 0
        row: dict[str, int | str] = {"article_id": item}
        for col_name, rank_map in source_maps.items():
            if item in rank_map:
                row[col_name] = rank_map[item]
                src_count += 1
            else:
                row[col_name] = 999
        row["src_count"] = src_count
        rows.append(row)
    return rows


def fill_candidates_with_fallback(
    primary_items: Sequence[str],
    fallback_items: Sequence[str],
    max_candidates: int = 100,
) -> list[str]:
    """Keep ordered `primary_items` and pad up to `max_candidates` using `fallback_items` without duplicates."""
    out: list[str] = []
    seen: set[str] = set()
    for seq in (primary_items, fallback_items):
        for item in seq:
            if item not in seen:
                seen.add(item)
                out.append(item)
                if len(out) >= max_candidates:
                    return out
    return out


def compute_user_repurchase_candidates(
    history_df: pd.DataFrame,
    target_week: int,
    decay_lambda: float = 0.08,
    max_items: int = 25,
) -> dict[int, list[str]]:
    """Compute time-decayed repurchase candidates per `customer_idx` with zero-leakage guard.

    `history_df` must contain columns `customer_idx`, `article_id`, `t_dat`.
    """
    if history_df.empty:
        return {}

    dates = pd.to_datetime(history_df["t_dat"]).dt.date
    max_dt: date = dates.max()
    validate_no_temporal_leakage(max_dt, target_week)

    week_start, _ = hm_week_num_to_date_range(target_week)
    cutoff_ordinal = week_start.toordinal() - 1
    delta_days = np.maximum(0, cutoff_ordinal - dates.map(lambda d: d.toordinal()).to_numpy())
    weights = np.exp(-float(decay_lambda) * delta_days)

    scored = pd.DataFrame(
        {
            "customer_idx": history_df["customer_idx"].to_numpy(dtype=np.int64),
            "article_id": history_df["article_id"].astype(str).to_numpy(),
            "weight": weights,
        }
    )
    agg = (
        scored.groupby(["customer_idx", "article_id"], as_index=False, sort=False)["weight"]
        .sum()
        .sort_values(["customer_idx", "weight", "article_id"], ascending=[True, False, True], kind="mergesort")
    )

    result: dict[int, list[str]] = {}
    for uid, grp in agg.groupby("customer_idx", sort=False):
        result[int(uid)] = grp["article_id"].head(max_items).tolist()
    return result


def compute_user_cooccurrence_candidates(
    history_df: pd.DataFrame,
    cooc_map: Mapping[str, Sequence[tuple[str, float]]],
    target_week: int,
    decay_lambda: float = 0.08,
    recent_seed_items: int = 10,
    max_items: int = 100,
) -> dict[int, list[str]]:
    """Generate co-occurrence candidates from up to `recent_seed_items` most recent purchases per user."""
    if history_df.empty or not cooc_map:
        return {}

    dates = pd.to_datetime(history_df["t_dat"]).dt.date
    max_dt: date = dates.max()
    validate_no_temporal_leakage(max_dt, target_week)

    week_start, _ = hm_week_num_to_date_range(target_week)
    cutoff_ordinal = week_start.toordinal() - 1

    work = pd.DataFrame(
        {
            "customer_idx": history_df["customer_idx"].to_numpy(dtype=np.int64),
            "article_id": history_df["article_id"].astype(str).to_numpy(),
            "ord": dates.map(lambda d: d.toordinal()).to_numpy(),
        }
    )
    # Keep most recent date per (customer_idx, article_id), then top `recent_seed_items` per user
    work = (
        work.sort_values(["customer_idx", "ord", "article_id"], ascending=[True, False, True], kind="mergesort")
        .drop_duplicates(subset=["customer_idx", "article_id"], keep="first")
    )

    result: dict[int, list[str]] = {}
    for uid, grp in work.groupby("customer_idx", sort=False):
        seeds = grp.head(recent_seed_items)
        scores: dict[str, float] = defaultdict(float)
        for art_id, ord_val in zip(seeds["article_id"], seeds["ord"]):
            neighbors = cooc_map.get(art_id)
            if not neighbors:
                continue
            delta = max(0, cutoff_ordinal - int(ord_val))
            src_w = math.exp(-float(decay_lambda) * delta)
            for co_id, cos_score in neighbors:
                scores[co_id] += src_w * float(cos_score)
        if scores:
            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
            result[int(uid)] = [k for k, _ in ranked[:max_items]]
    return result


def build_baseline_predictions(
    eval_users: Sequence[int],
    user_age_buckets: Mapping[int, str],
    global_pop: Sequence[str],
    age_pop_map: Mapping[str, Sequence[str]],
    repurchase_map: Mapping[int, Sequence[str]],
    cooc_cand_map: Mapping[int, Sequence[str]],
    max_candidates: int = 100,
) -> dict[str, dict[int, list[str]]]:
    """Construct top-`max_candidates` prediction lists for all 5 L0 & L1 baseline configurations."""
    l0_global: dict[int, list[str]] = {}
    l0_age: dict[int, list[str]] = {}
    l1_repurchase: dict[int, list[str]] = {}
    l1_cooc: dict[int, list[str]] = {}
    l1_hybrid: dict[int, list[str]] = {}

    global_top = list(global_pop)[:max_candidates]

    for uid in eval_users:
        bucket = user_age_buckets.get(uid, "")
        age_list = list(age_pop_map.get(bucket, ()))
        if not age_list:
            age_list = global_top
        else:
            age_list = fill_candidates_with_fallback(age_list, global_top, max_candidates=max_candidates)

        rep_list = list(repurchase_map.get(uid, ()))
        cooc_list = list(cooc_cand_map.get(uid, ()))

        l0_global[uid] = global_top
        l0_age[uid] = age_list
        l1_repurchase[uid] = fill_candidates_with_fallback(rep_list, age_list, max_candidates=max_candidates)
        l1_cooc[uid] = fill_candidates_with_fallback(cooc_list, age_list, max_candidates=max_candidates)

        merged = merge_candidate_sources(
            repurchase_items=rep_list,
            cooccurrence_items=cooc_list,
            age_popular_items=age_list,
            max_candidates=max_candidates,
        )
        l1_hybrid[uid] = [str(row["article_id"]) for row in merged]

    return {
        "L0_global_pop": l0_global,
        "L0_age_pop": l0_age,
        "L1_repurchase": l1_repurchase,
        "L1_cooccurrence": l1_cooc,
        "L1_hybrid_heuristic": l1_hybrid,
    }
