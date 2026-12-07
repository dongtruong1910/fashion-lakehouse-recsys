"""Shared 24-column online/offline feature builder aligned with `UnifiedLGBMRanker.FEATURE_COLUMNS`.

Guarantees exact column order (`FEATURE_COLUMNS`), valid dtypes, and zero NaN/Inf values for both
warm returning customers and cold-start users with empty interaction history.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.recsys.lgbm_ranker import FEATURE_COLUMNS
from src.utils.id_utils import normalize_article_id

DEFAULT_MEDIAN_USER_AGE: int = 32
DEFAULT_ONLINE_RATIO: float = 0.704
MISSING_RANK: int = 999
MISSING_DAYS: int = 999


def age_to_bucket(age: int | float | None) -> str:
    """Map numeric customer age to canonical H&M `age_bucket` (`DATA_CONTRACTS.md` Section 2.1)."""
    if age is None:
        return "31-45"
    try:
        age_val = int(round(float(age)))
    except (TypeError, ValueError):
        return "31-45"
    if age_val <= 22:
        return "16-22"
    if age_val <= 30:
        return "23-30"
    if age_val <= 45:
        return "31-45"
    return "46+"


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        f = float(val)
        return int(round(f)) if np.isfinite(f) else int(default)
    except (TypeError, ValueError):
        return int(default)


def build_online_candidate_features(
    candidate_ids: Sequence[str],
    catalog_store: Any,
    recent_article_ids: Sequence[str] | None = None,
    user_profile: Mapping[str, Any] | None = None,
    source_ranks: Mapping[str, Mapping[str, int]] | None = None,
    tt_scores: Mapping[str, float] | None = None,
    als_scores: Mapping[str, float] | None = None,
    visual_embeddings: Mapping[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Construct the exact 24-column `FEATURE_COLUMNS` DataFrame for online LightGBM `L4` scoring.

    Args:
        candidate_ids: Deduplicated list of candidate `article_id`s (up to 120).
        catalog_store: `CatalogMemoryStore` (or compatible object with `get_item()`).
        recent_article_ids: Customer's recent session `article_id`s (index 0 = most recent).
        user_profile: Optional dict from Redis `user:{customer_id}:profile` (`age`, `avg_price`,
            `online_ratio`, `total_tx_4w`).
        source_ranks: Dict mapping source key (`repurchase`, `cooc`, `age_pop`, `als`, `twotower`)
            to `{article_id: 1-based rank}`.
        tt_scores: Optional `{article_id: float}` dot-product score from Two-Tower.
        als_scores: Optional `{article_id: float}` score from ALS (defaults to `0.0` online).
        visual_embeddings: Optional `{article_id: np.ndarray(768,)}` for exact visual affinity;
            when absent, falls back to Two-Tower cosine affinity with recent items (or `0.0` for
            cold-start users) so `visual_affinity_score` is always finite and meaningful.

    Returns:
        `pd.DataFrame` with exact columns `FEATURE_COLUMNS`, guaranteed 0 NaN and 0 Inf.
    """
    if not candidate_ids:
        return pd.DataFrame(columns=list(FEATURE_COLUMNS))

    norm_cands = [normalize_article_id(aid) for aid in candidate_ids]
    norm_recent: list[str] = []
    for raw_r in recent_article_ids or ():
        try:
            norm_recent.append(normalize_article_id(raw_r))
        except ValueError:
            continue

    profile = user_profile or {}
    ranks_map = source_ranks or {}
    rep_ranks = ranks_map.get("repurchase", {})
    cooc_ranks = ranks_map.get("cooc", {})
    age_pop_ranks = ranks_map.get("age_pop", {})
    als_ranks = ranks_map.get("als", {})
    tt_ranks = ranks_map.get("twotower", {})
    tt_score_map = tt_scores or {}
    als_score_map = als_scores or {}

    # Aggregate user session statistics from recent items
    recent_counts = Counter(norm_recent)
    recent_first_pos: dict[str, int] = {}
    recent_ptypes: Counter[int] = Counter()
    recent_colours: Counter[int] = Counter()
    recent_prices: list[float] = []

    for pos, r_aid in enumerate(norm_recent):
        if r_aid not in recent_first_pos:
            recent_first_pos[r_aid] = pos
        item_rec = catalog_store.get_item(r_aid) if catalog_store is not None else None
        if item_rec is not None:
            recent_ptypes[_safe_int(item_rec.get("product_type_no"), 0)] += 1
            recent_colours[_safe_int(item_rec.get("colour_group_code"), 0)] += 1
            p_val = _safe_float(item_rec.get("item_price", item_rec.get("price", 0.0)), 0.0)
            if p_val > 0.0:
                recent_prices.append(p_val)

    total_recent = max(1, len(norm_recent))
    has_recent = len(norm_recent) > 0

    user_age = _safe_int(profile.get("age"), DEFAULT_MEDIAN_USER_AGE)
    if user_age <= 0 or user_age > 120:
        user_age = DEFAULT_MEDIAN_USER_AGE

    user_online_ratio = float(
        np.clip(_safe_float(profile.get("online_ratio"), DEFAULT_ONLINE_RATIO), 0.0, 1.0)
    )
    user_total_tx_4w = max(
        0,
        _safe_int(profile.get("total_tx_4w"), len(norm_recent)),
    )

    avg_price_raw = profile.get("avg_price")
    user_avg_price: float | None = None
    if avg_price_raw is not None and str(avg_price_raw).strip() != "":
        ap = _safe_float(avg_price_raw, -1.0)
        if ap > 0.0:
            user_avg_price = ap
    if user_avg_price is None and recent_prices:
        user_avg_price = float(np.mean(recent_prices))

    # Build user recent mean vector for visual_affinity_score (exact visual if available, else TT proxy)
    user_vis_mean: np.ndarray | None = None
    if has_recent and visual_embeddings:
        vis_vecs = [
            np.asarray(visual_embeddings[aid], dtype=np.float32)
            for aid in norm_recent[:5]
            if aid in visual_embeddings
        ]
        if vis_vecs:
            mean_v = np.mean(np.stack(vis_vecs, axis=0), axis=0)
            norm_v = float(np.linalg.norm(mean_v))
            if norm_v > 1e-12:
                user_vis_mean = (mean_v / norm_v).astype(np.float32)

    user_tt_recent_mean: np.ndarray | None = None
    if has_recent and user_vis_mean is None and catalog_store is not None and hasattr(
        catalog_store, "get_tt_vector"
    ):
        tt_vecs = []
        for aid in norm_recent[:5]:
            tv = catalog_store.get_tt_vector(aid)
            if tv is not None:
                tt_vecs.append(np.asarray(tv, dtype=np.float32))
        if tt_vecs:
            mean_t = np.mean(np.stack(tt_vecs, axis=0), axis=0)
            norm_t = float(np.linalg.norm(mean_t))
            if norm_t > 1e-12:
                user_tt_recent_mean = (mean_t / norm_t).astype(np.float32)

    rows: list[dict[str, Any]] = []
    for aid in norm_cands:
        item_rec = catalog_store.get_item(aid) if catalog_store is not None else None
        item_rec = item_rec or {}

        r_rep = _safe_int(rep_ranks.get(aid, MISSING_RANK), MISSING_RANK)
        r_cooc = _safe_int(cooc_ranks.get(aid, MISSING_RANK), MISSING_RANK)
        r_age = _safe_int(age_pop_ranks.get(aid, MISSING_RANK), MISSING_RANK)
        r_als = _safe_int(als_ranks.get(aid, MISSING_RANK), MISSING_RANK)
        r_tt = _safe_int(tt_ranks.get(aid, MISSING_RANK), MISSING_RANK)

        src_cnt = sum(1 for r in (r_rep, r_cooc, r_age, r_als, r_tt) if r < MISSING_RANK)
        src_cnt = max(1, src_cnt)

        als_sc = _safe_float(als_score_map.get(aid, 0.0), 0.0)
        tt_sc = _safe_float(tt_score_map.get(aid, 0.0), 0.0)

        vis_aff = 0.0
        if user_vis_mean is not None and visual_embeddings and aid in visual_embeddings:
            iv = np.asarray(visual_embeddings[aid], dtype=np.float32)
            iv_n = float(np.linalg.norm(iv))
            if iv_n > 1e-12:
                vis_aff = float(np.dot(user_vis_mean, iv / iv_n))
        elif user_tt_recent_mean is not None and catalog_store is not None and hasattr(
            catalog_store, "get_tt_vector"
        ):
            tv = catalog_store.get_tt_vector(aid)
            if tv is not None:
                tv_f = np.asarray(tv, dtype=np.float32)
                tv_n = float(np.linalg.norm(tv_f))
                if tv_n > 1e-12:
                    vis_aff = float(np.dot(user_tt_recent_mean, tv_f / tv_n))

        ptype_no = _safe_int(item_rec.get("product_type_no"), 0)
        colour_code = _safe_int(item_rec.get("colour_group_code"), 0)
        index_no = _safe_int(item_rec.get("index_group_no"), 0)
        garment_no = _safe_int(item_rec.get("garment_group_no"), 0)

        item_price = max(0.0, _safe_float(item_rec.get("item_price", item_rec.get("price", 0.0)), 0.0))
        price_diff = (item_price - user_avg_price) if user_avg_price is not None else 0.0

        s1w = max(0, _safe_int(item_rec.get("item_sales_1w"), 0))
        s4w = max(0, _safe_int(item_rec.get("item_sales_4w"), 0))
        trend_ratio = _safe_float(
            item_rec.get("item_trend_ratio"),
            float(s1w) / (float(s4w) / 4.0 + 1.0),
        )

        ui_cnt = int(recent_counts.get(aid, 0))
        days_since = 0 if aid in recent_first_pos else MISSING_DAYS
        ptype_aff = (float(recent_ptypes.get(ptype_no, 0)) / float(total_recent)) if has_recent else 0.0
        colour_aff = (float(recent_colours.get(colour_code, 0)) / float(total_recent)) if has_recent else 0.0

        rows.append(
            {
                "src_repurchase_rank": r_rep,
                "src_cooc_rank": r_cooc,
                "src_age_pop_rank": r_age,
                "src_als_rank": r_als,
                "src_twotower_rank": r_tt,
                "src_count": src_cnt,
                "als_score": als_sc,
                "tt_score": tt_sc,
                "visual_affinity_score": vis_aff,
                "user_item_purchase_cnt": ui_cnt,
                "days_since_last_buy_item": days_since,
                "user_ptype_affinity": ptype_aff,
                "user_colour_affinity": colour_aff,
                "price_diff_user_avg": price_diff,
                "item_sales_1w": s1w,
                "item_sales_4w": s4w,
                "item_trend_ratio": trend_ratio,
                "user_age": user_age,
                "user_total_tx_4w": user_total_tx_4w,
                "user_online_ratio": user_online_ratio,
                "product_type_no": ptype_no,
                "colour_group_code": colour_code,
                "index_group_no": index_no,
                "garment_group_no": garment_no,
            }
        )

    df = pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))

    # Enforce strict numeric dtypes and 0 NaN / 0 Inf
    int16_cols = (
        "src_repurchase_rank",
        "src_cooc_rank",
        "src_age_pop_rank",
        "src_als_rank",
        "src_twotower_rank",
        "user_item_purchase_cnt",
        "days_since_last_buy_item",
        "user_age",
        "user_total_tx_4w",
    )
    int32_cols = (
        "item_sales_1w",
        "item_sales_4w",
        "product_type_no",
        "colour_group_code",
        "index_group_no",
        "garment_group_no",
    )
    float32_cols = (
        "als_score",
        "tt_score",
        "visual_affinity_score",
        "user_ptype_affinity",
        "user_colour_affinity",
        "price_diff_user_avg",
        "item_trend_ratio",
        "user_online_ratio",
    )

    df["src_count"] = np.nan_to_num(df["src_count"].to_numpy(dtype=np.float32), nan=1.0).astype(np.int8)
    for col in int16_cols:
        df[col] = np.nan_to_num(df[col].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.int16
        )
    for col in int32_cols:
        df[col] = np.nan_to_num(df[col].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.int32
        )
    for col in float32_cols:
        df[col] = np.nan_to_num(df[col].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )

    return df[list(FEATURE_COLUMNS)]
