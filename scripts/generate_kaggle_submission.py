"""Generate & verify Kaggle H&M submission (`submission.csv` + `submission.csv.zip`) using L4_expanded_120.

Uses:
- Target week `105` (`2020-09-23` .. `2020-09-29`), strictly using history `<= 2020-09-22` (`weeks 89..104`).
- Fresh Week 105 Time-Decayed Popularity (`global` & `age_bucket`, 28d, decay=0.08) + Item 1w/4w stats.
- Fresh Week 105 Repurchase & Co-occurrence (using `gold/cooccurrence_all/target_week=104`).
- ALS factors (`gold/als_{user,item}_factors/target_week=104`, GPU batch top-k).
- Two-Tower Neural Retrieval (`models/two_tower_best.pt`, GPU user encoding with real Week 89..104 histories).
- GPU Visual Affinity (`gold/visual_embeddings.parquet`, 768d FashionSigLIP).
- Pre-trained LightGBM L4 Ranker (`models/lgbm_ranker.txt`, 473 trees, 24 FEATURE_COLUMNS).

Memory-safe for 24GB RAM + RTX 4060 8GB VRAM:
- Pure cold customers (0 tx in weeks 89..104 and no ALS factor) are scored ONCE per unique `(age_bucket, user_age)`.
- Active / ALS-warm customers are processed in chunks (`--chunk-size 25000`).
- Preserves exact `customer_id` order of `data/raw/hm/sample_submission.csv` (`1,371,980` rows).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import gc
import json
from pathlib import Path
import re
import sys
import time
import zipfile
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.batch.b5_als_model import compute_als_topk_batch
from src.recsys.baselines import (
    compute_user_cooccurrence_candidates,
    compute_user_repurchase_candidates,
    fill_candidates_with_fallback,
    merge_candidate_sources_balanced,
)
from src.recsys.build_candidate_features import _read_tx_weeks_delta, read_delta_active_parquet
from src.recsys.features_gpu import compute_visual_affinity_batch_numpy_or_torch
from src.recsys.integrate_two_tower_l4 import (
    _encode_catalog_vectors,
    _scan_first_seen_weeks,
    load_two_tower_checkpoint,
)
from src.recsys.lgbm_ranker import FEATURE_COLUMNS
from src.recsys.train_two_tower import _build_eval_user_histories, _load_visual_embedding_matrix
from src.utils.config import get_model_config, get_paths_config
from src.utils.id_utils import (
    hm_week_num_to_date_range,
    normalize_article_id,
    validate_no_temporal_leakage,
)

ARTICLE_ID_RE = re.compile(r"^[0-9]{10}$")


def compute_week105_popularity(
    hist_df: pd.DataFrame,
    user_bucket_list: list[str],
    cutoff_date: date,
    decay_lambda: float = 0.08,
    lookback_days: int = 28,
    top_k: int = 200,
) -> tuple[list[str], dict[str, list[str]]]:
    """Compute fresh time-decayed Global & Age-Bucket popularity matching `b3_popularity.py`."""
    cutoff_ord = cutoff_date.toordinal()
    min_ord = cutoff_ord - (lookback_days - 1)
    sub = hist_df[hist_df["t_dat_ord"] >= min_ord]
    if sub.empty:
        return [], {}

    days_ago = (cutoff_ord - sub["t_dat_ord"].to_numpy(dtype=np.int32)).astype(np.float32)
    weights = np.exp(-float(decay_lambda) * days_ago)

    # Global popularity
    pop_g_df = pd.DataFrame({"article_id": sub["article_id"].to_numpy(), "w": weights})
    g_scores = pop_g_df.groupby("article_id", sort=False)["w"].sum().sort_values(ascending=False)
    global_pop = [normalize_article_id(str(a)) for a in g_scores.head(top_k).index.tolist()]

    # Age-bucket popularity
    u_arr = sub["customer_idx"].to_numpy(dtype=np.int32)
    buckets = [user_bucket_list[int(u)] if int(u) < len(user_bucket_list) else "Unknown" for u in u_arr]
    pop_a_df = pd.DataFrame(
        {"age_bucket": buckets, "article_id": sub["article_id"].to_numpy(), "w": weights}
    )
    a_scores = pop_a_df.groupby(["age_bucket", "article_id"], sort=False)["w"].sum().reset_index()
    a_scores = a_scores.sort_values(["age_bucket", "w", "article_id"], ascending=[True, False, True])

    age_pop_map: dict[str, list[str]] = defaultdict(list)
    for b, grp in a_scores.groupby("age_bucket", sort=False):
        age_pop_map[str(b)] = [normalize_article_id(str(a)) for a in grp["article_id"].head(top_k).tolist()]

    return global_pop, dict(age_pop_map)


def score_user_chunk_l4(
    chunk_users: np.ndarray,
    hist_chunk: pd.DataFrame,
    *,
    target_week: int,
    cutoff_ord: int,
    ref_day_int: int,
    item_to_dense: dict[str, int],
    item_meta: dict[str, np.ndarray],
    item_s1w_lut: np.ndarray,
    item_s4w_lut: np.ndarray,
    item_price_lut: np.ndarray,
    emb_matrix: np.ndarray,
    has_emb_item: np.ndarray,
    user_age_arr: np.ndarray,
    user_bucket_list: list[str],
    age_idx_arr: np.ndarray,
    global_pop: list[str],
    age_pop_map: dict[str, list[str]],
    cooc_map: dict[str, list[tuple[str, float]]],
    als_u_row_map: dict[int, int],
    als_u_mat_all: np.ndarray,
    als_i_ids: list[str],
    als_i_mat: np.ndarray,
    i_als_dense: np.ndarray,
    tt_model: Any,
    tt_vocab: dict[str, Any],
    tt_item_vecs_gpu: torch.Tensor,
    tt_pt_lut: torch.Tensor,
    tt_cl_lut: torch.Tensor,
    unseen_idx_np: np.ndarray,
    unseen_t: torch.Tensor,
    unseen_mat_t: torch.Tensor | None,
    booster: lgb.Booster,
    device: torch.device,
    decay_lambda: float = 0.03,
    rep_max_items: int = 30,
    cand_pool_size: int = 100,
) -> dict[int, str]:
    """Run full L4_expanded_120 pipeline on one chunk of users and return `{customer_idx: '12 space-sep ids'}`."""
    n_chunk = len(chunk_users)
    if n_chunk == 0:
        return {}

    u_to_row = {int(uid): r for r, uid in enumerate(chunk_users.tolist())}
    item_to_idx = tt_vocab["item_to_idx"]
    idx_to_aid = tt_vocab["idx_to_article_id"]
    num_items = int(tt_vocab["num_items"])

    # 1. Per-user historical stats from `hist_chunk` (weeks 89..104)
    if not hist_chunk.empty:
        a_dense_h = hist_chunk["article_id"].map(item_to_dense).fillna(0).to_numpy(dtype=np.int32)
        hist_work = hist_chunk.copy()
        hist_work["article_dense"] = a_dense_h
        hist_work["ptype_no"] = item_meta["product_type_no"][a_dense_h]
        hist_work["colour_code"] = item_meta["colour_group_code"][a_dense_h]

        user_avg_price = hist_work.groupby("customer_idx", sort=False)["price"].mean().to_dict()
        user_tx_16w = hist_work.groupby("customer_idx", sort=False).size().to_dict()
        user_tx_4w = (
            hist_work[hist_work["week_num"] >= (target_week - 4)]
            .groupby("customer_idx", sort=False)
            .size()
            .to_dict()
        )
        user_online_cnt = (
            hist_work[hist_work["sales_channel_id"] == 2]
            .groupby("customer_idx", sort=False)
            .size()
            .to_dict()
        )

        ui_grp = hist_work.groupby(["customer_idx", "article_dense"], sort=False).agg(
            cnt=("t_dat_ord", "size"),
            last_ord=("t_dat_ord", "max"),
        )
        ui_cnt_map: dict[tuple[int, int], int] = {}
        ui_days_map: dict[tuple[int, int], int] = {}
        for (uid, a_idx), row in zip(ui_grp.index, ui_grp.itertuples(index=False)):
            key = (int(uid), int(a_idx))
            ui_cnt_map[key] = int(row.cnt)
            ui_days_map[key] = min(999, max(0, cutoff_ord - int(row.last_ord)))

        upt_counts = hist_work.groupby(["customer_idx", "ptype_no"], sort=False).size().to_dict()
        ucol_counts = hist_work.groupby(["customer_idx", "colour_code"], sort=False).size().to_dict()

        # Recent-5 visual items
        user_recent_idx = np.zeros((n_chunk, 5), dtype=np.int32)
        user_recent_mask = np.zeros((n_chunk, 5), dtype=np.float32)
        hist_vis = hist_work[has_emb_item[a_dense_h]].sort_values(
            ["customer_idx", "t_dat_ord", "article_id"], ascending=[True, False, True], kind="mergesort"
        )
        for uid, grp in hist_vis.groupby("customer_idx", sort=False):
            r_idx = u_to_row[int(uid)]
            items_5 = grp["article_dense"].head(5).to_numpy(dtype=np.int32)
            k_len = len(items_5)
            user_recent_idx[r_idx, :k_len] = items_5
            user_recent_mask[r_idx, :k_len] = 1.0

        # Repurchase & Co-occurrence (8-week window)
        hist_8w = hist_work[hist_work["week_num"] >= (target_week - 8)][["customer_idx", "article_id", "t_dat"]]
        repurchase_map = compute_user_repurchase_candidates(
            hist_8w, target_week=target_week, decay_lambda=decay_lambda, max_items=rep_max_items
        )
        cooc_cand_map = compute_user_cooccurrence_candidates(
            hist_8w,
            cooc_map=cooc_map,
            target_week=target_week,
            decay_lambda=decay_lambda,
            recent_seed_items=10,
            max_items=cand_pool_size,
        )
    else:
        hist_work = hist_chunk
        user_avg_price, user_tx_16w, user_tx_4w, user_online_cnt = {}, {}, {}, {}
        ui_cnt_map, ui_days_map, upt_counts, ucol_counts = {}, {}, {}, {}
        user_recent_idx = np.zeros((n_chunk, 5), dtype=np.int32)
        user_recent_mask = np.zeros((n_chunk, 5), dtype=np.float32)
        repurchase_map, cooc_cand_map = {}, {}

    # 2. ALS Top-100 & dense user factor slice for this chunk
    als_rank = i_als_dense.shape[1]
    u_als_dense = np.zeros((n_chunk, als_rank), dtype=np.float32)
    als_chunk_uids: list[int] = []
    als_chunk_rows: list[int] = []
    for r_idx, uid in enumerate(chunk_users.tolist()):
        a_row = als_u_row_map.get(int(uid))
        if a_row is not None:
            u_als_dense[r_idx] = als_u_mat_all[a_row]
            als_chunk_uids.append(int(uid))
            als_chunk_rows.append(a_row)

    if als_chunk_uids and len(als_i_ids) > 0:
        u_ids_als_np = np.asarray(als_chunk_uids, dtype=np.int64)
        u_mat_als_np = als_u_mat_all[np.asarray(als_chunk_rows, dtype=np.int64)]
        als_cand_map, _ = compute_als_topk_batch(
            user_ids=u_ids_als_np,
            user_factors=u_mat_als_np,
            item_ids=als_i_ids,
            item_factors=als_i_mat,
            top_k=cand_pool_size,
            batch_size=2048,
            device=device.type,
        )
    else:
        als_cand_map = {}

    # 3. Two-Tower User Encoding + Top-100 General & Top-20 Unseen on GPU
    eval_hist = _build_eval_user_histories(
        eval_users=chunk_users,
        tx_hist_df=hist_work if not hist_work.empty else pd.DataFrame(columns=["customer_idx", "article_id", "t_dat"]),
        item_to_idx=item_to_idx,
        user_age_idx_arr=age_idx_arr,
        ref_day_int=ref_day_int,
        max_seq_len=15,
    )
    u_vecs_gpu = torch.zeros((n_chunk, tt_item_vecs_gpu.shape[1]), dtype=torch.float32, device=device)
    hist_it_t = torch.from_numpy(eval_hist["hist_items"]).long()
    hist_d_t = torch.from_numpy(eval_hist["hist_days"]).float()
    age_t = torch.from_numpy(eval_hist["age_idx"]).long()
    with torch.no_grad():
        for s in range(0, n_chunk, 2048):
            e = min(s + 2048, n_chunk)
            bh = hist_it_t[s:e].to(device)
            bd = hist_d_t[s:e].to(device)
            ba = age_t[s:e].to(device)
            u_vecs_gpu[s:e] = tt_model.encode_users(
                bh, tt_pt_lut[bh], tt_cl_lut[bh], bh == 0, ba, hist_decay_days=bd
            ).float()

    full_t = tt_item_vecs_gpu[1:].T
    top100_gen = np.zeros((n_chunk, min(100, num_items)), dtype=np.int32)
    top20_unseen = np.zeros((n_chunk, min(20, max(1, len(unseen_idx_np)))), dtype=np.int32)
    with torch.no_grad():
        for s in range(0, n_chunk, 2048):
            e = min(s + 2048, n_chunk)
            uv = u_vecs_gpu[s:e]
            _, g_idx = torch.topk(uv @ full_t, k=top100_gen.shape[1], dim=1)
            top100_gen[s:e] = (g_idx + 1).cpu().numpy().astype(np.int32)
            if unseen_mat_t is not None and len(unseen_idx_np) > 0:
                k_u = min(20, len(unseen_idx_np))
                _, u_pos = torch.topk(uv @ unseen_mat_t, k=k_u, dim=1)
                top20_unseen[s:e, :k_u] = unseen_t[u_pos].cpu().numpy().astype(np.int32)

    # 4. Merge WP-3 (100) + Two-Tower (+10 gen +10 unseen => <=120) per user
    cand_article_ids: list[str] = []
    cand_user_ids: list[int] = []
    cand_user_rows: list[int] = []
    src_rep_ranks: list[int] = []
    src_cooc_ranks: list[int] = []
    src_age_ranks: list[int] = []
    src_als_ranks: list[int] = []
    src_tt_ranks: list[int] = []
    src_counts: list[int] = []

    # Cache filled age_pop lists per bucket
    filled_age_cache: dict[str, list[str]] = {}

    for r_idx, uid in enumerate(chunk_users.tolist()):
        bucket = user_bucket_list[uid] if uid < len(user_bucket_list) else ""
        if bucket not in filled_age_cache:
            filled_age_cache[bucket] = fill_candidates_with_fallback(
                age_pop_map.get(bucket, ()), global_pop, max_candidates=cand_pool_size
            )
        age_list = filled_age_cache[bucket]
        rep_list = repurchase_map.get(uid, ())
        cooc_list = cooc_cand_map.get(uid, ())
        als_list = als_cand_map.get(uid, ())

        merged = merge_candidate_sources_balanced(
            repurchase_items=rep_list,
            cooccurrence_items=cooc_list,
            als_items=als_list,
            age_popular_items=age_list,
            global_popular_items=global_pop,
            max_candidates=cand_pool_size,
        )

        gen_row = top100_gen[r_idx].tolist()
        unseen_row = top20_unseen[r_idx].tolist() if len(unseen_idx_np) > 0 else []
        gen_rmap = {it: rk for rk, it in enumerate(gen_row, start=1)}
        uns_rmap = {it: 100 + rk for rk, it in enumerate(unseen_row, start=1) if it > 0}

        wp3_idx_set: set[int] = set()
        for row in merged:
            aid = str(row["article_id"])
            tt_i = item_to_idx.get(aid, 0)
            wp3_idx_set.add(tt_i)
            tt_r = gen_rmap.get(tt_i, uns_rmap.get(tt_i, 999))
            cand_article_ids.append(aid)
            cand_user_ids.append(uid)
            cand_user_rows.append(r_idx)
            src_rep_ranks.append(int(row["src_repurchase_rank"]))
            src_cooc_ranks.append(int(row["src_cooc_rank"]))
            src_age_ranks.append(int(row["src_age_pop_rank"]))
            src_als_ranks.append(int(row["src_als_rank"]))
            src_tt_ranks.append(int(tt_r))
            src_counts.append(int(row["src_count"]) + (1 if tt_r < 999 else 0))

        added: set[int] = set()
        g_cnt = 0
        for it in gen_row:
            if g_cnt >= 10:
                break
            if it > 0 and it not in wp3_idx_set and it not in added:
                added.add(it)
                cand_article_ids.append(idx_to_aid[it])
                cand_user_ids.append(uid)
                cand_user_rows.append(r_idx)
                src_rep_ranks.append(999)
                src_cooc_ranks.append(999)
                src_age_ranks.append(999)
                src_als_ranks.append(999)
                src_tt_ranks.append(int(gen_rmap[it]))
                src_counts.append(1)
                g_cnt += 1

        u_cnt = 0
        for it in unseen_row:
            if u_cnt >= 10:
                break
            if it > 0 and it not in wp3_idx_set and it not in added:
                added.add(it)
                cand_article_ids.append(idx_to_aid[it])
                cand_user_ids.append(uid)
                cand_user_rows.append(r_idx)
                src_rep_ranks.append(999)
                src_cooc_ranks.append(999)
                src_age_ranks.append(999)
                src_als_ranks.append(999)
                src_tt_ranks.append(int(uns_rmap[it]))
                src_counts.append(1)
                u_cnt += 1

    # 5. Compute all 24 FEATURE_COLUMNS in vectorized NumPy / GPU batches
    n_rows = len(cand_article_ids)
    u_rows_np = np.asarray(cand_user_rows, dtype=np.int32)
    u_ids_np = np.asarray(cand_user_ids, dtype=np.int32)
    a_dense_np = np.asarray([item_to_dense.get(aid, 0) for aid in cand_article_ids], dtype=np.int32)
    a_tt_idx_np = np.asarray([item_to_idx.get(aid, 0) for aid in cand_article_ids], dtype=np.int32)

    # Exact ALS score
    als_scores = np.zeros(n_rows, dtype=np.float32)
    for s in range(0, n_rows, 524_288):
        e = min(s + 524_288, n_rows)
        als_scores[s:e] = np.sum(u_als_dense[u_rows_np[s:e]] * i_als_dense[a_dense_np[s:e]], axis=1)

    # Exact Two-Tower score on GPU
    tt_scores = np.zeros(n_rows, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_rows, 524_288):
            e = min(s + 524_288, n_rows)
            ur = torch.from_numpy(u_rows_np[s:e]).to(device=device, dtype=torch.long)
            ii = torch.from_numpy(a_tt_idx_np[s:e]).to(device=device, dtype=torch.long)
            tt_scores[s:e] = (u_vecs_gpu[ur] * tt_item_vecs_gpu[ii]).sum(dim=1).cpu().numpy().astype(np.float32)

    del u_vecs_gpu

    # Exact Visual Affinity on GPU
    vis_scores = compute_visual_affinity_batch_numpy_or_torch(
        item_embeddings=emb_matrix,
        user_recent_item_indices=user_recent_idx,
        user_recent_mask=user_recent_mask,
        candidate_user_rows=u_rows_np,
        candidate_item_indices=a_dense_np,
        batch_size=262_144,
        device=device.type,
    )

    pt_arr = item_meta["product_type_no"][a_dense_np]
    col_arr = item_meta["colour_group_code"][a_dense_np]
    idx_arr = item_meta["index_group_no"][a_dense_np]
    garm_arr = item_meta["garment_group_no"][a_dense_np]

    item_s1w_col = item_s1w_lut[a_dense_np]
    item_s4w_col = item_s4w_lut[a_dense_np]
    item_trend_col = (
        item_s1w_col.astype(np.float32) / (item_s4w_col.astype(np.float32) / 4.0 + 1.0)
    ).astype(np.float32)

    u_age_col = user_age_arr[u_ids_np]
    u_tx4w_lut = np.asarray([int(user_tx_4w.get(int(uid), 0)) for uid in chunk_users], dtype=np.int16)
    u_tx16w_lut = np.asarray([int(user_tx_16w.get(int(uid), 0)) for uid in chunk_users], dtype=np.int32)
    u_online_lut = np.asarray(
        [
            (float(user_online_cnt.get(int(uid), 0)) / float(user_tx_16w[int(uid)]))
            if int(uid) in user_tx_16w
            else 0.704
            for uid in chunk_users
        ],
        dtype=np.float32,
    )
    u_avg_p_lut = np.asarray(
        [float(user_avg_price.get(int(uid), np.nan)) for uid in chunk_users], dtype=np.float32
    )

    u_tx4w_col = u_tx4w_lut[u_rows_np]
    u_online_col = u_online_lut[u_rows_np]
    u_avg_p_col = u_avg_p_lut[u_rows_np]
    price_diff_col = np.where(
        np.isnan(u_avg_p_col), 0.0, item_price_lut[a_dense_np] - u_avg_p_col
    ).astype(np.float32)

    if ui_cnt_map:
        ui_cnt_col = np.asarray(
            [ui_cnt_map.get((int(u), int(a)), 0) for u, a in zip(u_ids_np.tolist(), a_dense_np.tolist())],
            dtype=np.int16,
        )
        ui_days_col = np.asarray(
            [ui_days_map.get((int(u), int(a)), 999) for u, a in zip(u_ids_np.tolist(), a_dense_np.tolist())],
            dtype=np.int16,
        )
    else:
        ui_cnt_col = np.zeros(n_rows, dtype=np.int16)
        ui_days_col = np.full(n_rows, 999, dtype=np.int16)

    u_tot16_col = np.maximum(1, u_tx16w_lut[u_rows_np]).astype(np.float32)
    if upt_counts:
        u_ptype_aff_col = (
            np.asarray(
                [upt_counts.get((int(u), int(p)), 0) for u, p in zip(u_ids_np.tolist(), pt_arr.tolist())],
                dtype=np.float32,
            )
            / u_tot16_col
        ).astype(np.float32)
    else:
        u_ptype_aff_col = np.zeros(n_rows, dtype=np.float32)

    if ucol_counts:
        u_col_aff_col = (
            np.asarray(
                [ucol_counts.get((int(u), int(c)), 0) for u, c in zip(u_ids_np.tolist(), col_arr.tolist())],
                dtype=np.float32,
            )
            / u_tot16_col
        ).astype(np.float32)
    else:
        u_col_aff_col = np.zeros(n_rows, dtype=np.float32)

    # Assemble float32 matrix in exact FEATURE_COLUMNS order for fast LightGBM predict
    x_mat = np.column_stack(
        [
            np.asarray(src_rep_ranks, dtype=np.float32),
            np.asarray(src_cooc_ranks, dtype=np.float32),
            np.asarray(src_age_ranks, dtype=np.float32),
            np.asarray(src_als_ranks, dtype=np.float32),
            np.asarray(src_tt_ranks, dtype=np.float32),
            np.asarray(src_counts, dtype=np.float32),
            als_scores,
            tt_scores,
            vis_scores,
            ui_cnt_col.astype(np.float32),
            ui_days_col.astype(np.float32),
            u_ptype_aff_col,
            u_col_aff_col,
            price_diff_col,
            item_s1w_col.astype(np.float32),
            item_s4w_col.astype(np.float32),
            item_trend_col,
            u_age_col.astype(np.float32),
            u_tx4w_col.astype(np.float32),
            u_online_col,
            pt_arr.astype(np.float32),
            col_arr.astype(np.float32),
            idx_arr.astype(np.float32),
            garm_arr.astype(np.float32),
        ]
    )

    preds = booster.predict(x_mat, num_threads=-1)

    # 6. Extract Top-12 per user (rows are already contiguous by `u_rows_np`)
    out_preds: dict[int, str] = {}
    split_idx = np.flatnonzero(np.diff(u_rows_np)) + 1
    starts = np.concatenate(([0], split_idx))
    ends = np.concatenate((split_idx, [n_rows]))
    fallback_top12 = global_pop[:12]

    for s, e in zip(starts, ends):
        uid = int(u_ids_np[s])
        sc_slice = preds[s:e]
        k = min(12, e - s)
        # argpartition + sort top-k descending (fast & deterministic)
        if e - s > k:
            top_rel = np.argpartition(-sc_slice, k - 1)[:k]
            order = top_rel[np.argsort(-sc_slice[top_rel], kind="mergesort")]
        else:
            order = np.argsort(-sc_slice, kind="mergesort")

        top_items: list[str] = []
        seen: set[str] = set()
        for rel_i in order.tolist():
            aid = cand_article_ids[s + rel_i]
            if aid not in seen:
                seen.add(aid)
                top_items.append(aid)
                if len(top_items) == 12:
                    break
        if len(top_items) < 12:
            for aid in fallback_top12:
                if aid not in seen:
                    seen.add(aid)
                    top_items.append(aid)
                    if len(top_items) == 12:
                        break
        out_preds[uid] = " ".join(top_items)

    return out_preds


def verify_submission_csv(
    csv_path: Path,
    sample_sub_path: Path,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    """Strictly verify Kaggle H&M submission CSV against `sample_submission.csv`."""
    t0 = time.perf_counter()
    sub_df = pd.read_csv(csv_path, dtype=str)
    if list(sub_df.columns) != ["customer_id", "prediction"]:
        raise ValueError(f"Invalid header: {list(sub_df.columns)}")

    n_rows = len(sub_df)
    if expected_rows is not None and n_rows != expected_rows:
        raise ValueError(f"Row count mismatch: got {n_rows}, expected {expected_rows}")

    if sub_df["customer_id"].isna().any() or sub_df["prediction"].isna().any():
        raise ValueError("Submission contains NaN values!")

    # Verify exact customer_id match against sample_submission.csv
    sample_cids = pd.read_csv(sample_sub_path, usecols=["customer_id"], dtype=str, nrows=n_rows)
    if not sub_df["customer_id"].equals(sample_cids["customer_id"]):
        raise ValueError("customer_id column does not match sample_submission.csv in exact order!")

    # Verify every row has exactly 12 space-separated 10-char article_ids (12*10 + 11 spaces = 131 chars)
    lengths = sub_df["prediction"].str.len()
    bad_len = int((lengths != 131).sum())
    if bad_len > 0:
        raise ValueError(f"Found {bad_len} rows whose prediction length != 131 chars!")

    # Regex & uniqueness check on a 5,000-row stratified sample (first 2000, middle 1000, last 2000)
    sample_indices = sorted(
        set(list(range(min(2000, n_rows))) + list(range(max(0, n_rows // 2 - 500), min(n_rows, n_rows // 2 + 500))) + list(range(max(0, n_rows - 2000), n_rows)))
    )
    for idx in sample_indices:
        toks = sub_df["prediction"].iat[idx].split(" ")
        if len(toks) != 12 or len(set(toks)) != 12 or not all(ARTICLE_ID_RE.match(t) for t in toks):
            raise ValueError(f"Invalid prediction at row {idx}: '{sub_df['prediction'].iat[idx]}'")

    unique_preds = int(sub_df["prediction"].nunique())
    return {
        "verified": True,
        "num_rows": n_rows,
        "exact_customer_id_match": True,
        "nan_count": 0,
        "invalid_length_count": 0,
        "unique_prediction_lists": unique_preds,
        "verify_sec": round(time.perf_counter() - t0, 2),
        "sample_head_2": sub_df.head(2).to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Kaggle H&M submission (.csv + .csv.zip) using L4.")
    parser.add_argument("--chunk-size", type=int, default=25_000, help="Warm users per chunk (default: 25000).")
    parser.add_argument("--limit-users", type=int, default=None, help="Smoke-test limit on total users.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="reports/submissions",
        help="Output directory for CSV, ZIP, and verification JSON.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    target_week = 105
    w_start, w_end = hm_week_num_to_date_range(target_week)
    cutoff_date = w_start - timedelta(days=1)
    cutoff_ord = cutoff_date.toordinal()
    ref_day_int = int(
        (np.datetime64(w_start.isoformat(), "D") - np.datetime64("1970-01-01", "D")).astype(np.int32)
    )
    device = torch.device(args.device)

    paths = get_paths_config()
    model_cfg = get_model_config()
    decay_lambda = float(model_cfg.get("recsys", {}).get("baselines", {}).get("repurchase_decay_lambda", 0.03))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_smoke{args.limit_users}" if args.limit_users else ""
    csv_path = out_dir / f"hm_l4_week105_submission{suffix}.csv"
    zip_path = out_dir / f"hm_l4_week105_submission{suffix}.csv.zip"
    summary_path = out_dir / f"hm_l4_week105_submission{suffix}_summary.json"
    sample_sub_path = Path("data/raw/hm/sample_submission.csv")

    print(
        f"[Kaggle L4] target_week={target_week} ({w_start}..{w_end}), cutoff={cutoff_date}, "
        f"device={device}, chunk_size={args.chunk_size}, limit_users={args.limit_users}",
        flush=True,
    )

    # 1. Load Silver Articles & Customers
    articles_df = read_delta_active_parquet(
        paths["lakehouse"]["silver"]["articles"],
        columns=["article_id", "product_type_no", "colour_group_code", "index_group_no", "garment_group_no"],
    )
    articles_df["article_id"] = articles_df["article_id"].astype(str).map(normalize_article_id)
    articles_df = articles_df.sort_values("article_id", kind="mergesort").reset_index(drop=True)

    n_articles = len(articles_df)
    item_to_dense = {aid: i + 1 for i, aid in enumerate(articles_df["article_id"].tolist())}
    item_meta = {
        "product_type_no": np.concatenate(([0], articles_df["product_type_no"].to_numpy(dtype=np.int32))),
        "colour_group_code": np.concatenate(([0], articles_df["colour_group_code"].to_numpy(dtype=np.int32))),
        "index_group_no": np.concatenate(([0], articles_df["index_group_no"].to_numpy(dtype=np.int32))),
        "garment_group_no": np.concatenate(([0], articles_df["garment_group_no"].to_numpy(dtype=np.int32))),
    }

    customers_df = read_delta_active_parquet(
        paths["lakehouse"]["silver"]["customers"],
        columns=["customer_idx", "customer_id", "age", "age_bucket"],
    )
    max_uid = int(customers_df["customer_idx"].max())
    user_age_arr = np.full(max_uid + 1, 30, dtype=np.int16)
    user_bucket_list = ["Unknown"] * (max_uid + 1)
    cid_to_idx: dict[str, int] = {}
    for uid, cid, age_v, bkt in zip(
        customers_df["customer_idx"].to_numpy(dtype=np.int32),
        customers_df["customer_id"].astype(str).tolist(),
        customers_df["age"].fillna(30).to_numpy(dtype=np.int16),
        customers_df["age_bucket"].fillna("Unknown").astype(str).tolist(),
    ):
        u_int = int(uid)
        user_age_arr[u_int] = int(age_v)
        user_bucket_list[u_int] = bkt
        cid_to_idx[cid] = u_int
    del customers_df
    gc.collect()

    # Load exact Kaggle customer_id order
    sample_cids_df = pd.read_csv(
        sample_sub_path, usecols=["customer_id"], dtype=str, nrows=args.limit_users
    )
    target_cids = sample_cids_df["customer_id"].tolist()
    target_uids = np.asarray([cid_to_idx[c] for c in target_cids], dtype=np.int32)
    target_uid_set = set(target_uids.tolist())
    print(f"[Kaggle L4] Loaded {len(target_cids):,} target customers from sample_submission.csv.", flush=True)

    # 2. Load 16-week history (weeks 89..104) & verify zero leakage vs week 105
    hist_weeks = list(range(target_week - 16, target_week))
    hist_df = _read_tx_weeks_delta(
        paths["lakehouse"]["silver"]["transactions"],
        hist_weeks,
        columns=["t_dat", "customer_idx", "article_id", "price", "sales_channel_id", "week_num"],
    )
    hist_dates = pd.to_datetime(hist_df["t_dat"]).dt.date
    max_dt: date = hist_dates.max()
    validate_no_temporal_leakage(max_dt, target_week)
    hist_df["article_id"] = hist_df["article_id"].astype(str)
    hist_df["t_dat_ord"] = hist_dates.map(lambda d: d.toordinal()).to_numpy(dtype=np.int32)
    print(
        f"[Kaggle L4] Loaded 16w history ({len(hist_df):,} rows, max_dt={max_dt}).", flush=True
    )

    # 3. Fresh Week 105 Popularity & Item 1w/4w stats
    global_pop, age_pop_map = compute_week105_popularity(
        hist_df, user_bucket_list, cutoff_date=cutoff_date, decay_lambda=0.08, lookback_days=28, top_k=200
    )
    global_med_price = float(hist_df["price"].median())
    item_price_map = hist_df.groupby("article_id", sort=False)["price"].mean().to_dict()
    s1w_map = hist_df[hist_df["week_num"] == (target_week - 1)].groupby("article_id", sort=False).size().to_dict()
    s4w_map = hist_df[hist_df["week_num"] >= (target_week - 4)].groupby("article_id", sort=False).size().to_dict()

    n_items_dense = n_articles + 1
    item_s1w_lut = np.zeros(n_items_dense, dtype=np.int32)
    item_s4w_lut = np.zeros(n_items_dense, dtype=np.int32)
    item_price_lut = np.full(n_items_dense, global_med_price, dtype=np.float32)
    for aid, cnt in s1w_map.items():
        d = item_to_dense.get(aid, 0)
        if d > 0:
            item_s1w_lut[d] = int(cnt)
    for aid, cnt in s4w_map.items():
        d = item_to_dense.get(aid, 0)
        if d > 0:
            item_s4w_lut[d] = int(cnt)
    for aid, pr in item_price_map.items():
        d = item_to_dense.get(aid, 0)
        if d > 0:
            item_price_lut[d] = float(pr)

    # Filter & sort hist_df by customer_idx for O(log N) chunk slicing
    if args.limit_users is not None:
        hist_df = hist_df[hist_df["customer_idx"].isin(target_uid_set)].copy()
    hist_df = hist_df.sort_values("customer_idx", kind="mergesort").reset_index(drop=True)
    hist_uid_col = hist_df["customer_idx"].to_numpy(dtype=np.int32)
    users_with_hist = set(np.unique(hist_uid_col).tolist())

    # 4. Load Co-occurrence (target_week=104), ALS (target_week=104), Visual Embeddings, Two-Tower & LightGBM
    cooc_df = read_delta_active_parquet(
        paths["lakehouse"]["gold"]["cooccurrence_all"],
        partition_filter={"target_week": 104},
        columns=["article_id", "co_article_id", "cosine_score", "rank"],
    ).sort_values(["article_id", "rank"], kind="mergesort")
    cooc_map: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for aid, cid, sc in zip(cooc_df["article_id"], cooc_df["co_article_id"], cooc_df["cosine_score"]):
        cooc_map[str(aid)].append((str(cid), float(sc)))
    del cooc_df

    als_u_df = read_delta_active_parquet(
        paths["lakehouse"]["gold"]["als_user_factors"],
        partition_filter={"target_week": 104},
        columns=["customer_idx", "features"],
    )
    als_i_df = read_delta_active_parquet(
        paths["lakehouse"]["gold"]["als_item_factors"],
        partition_filter={"target_week": 104},
        columns=["article_id", "features"],
    )
    als_rank = len(als_i_df["features"].iloc[0]) if not als_i_df.empty else 64
    als_u_mat_all = np.asarray(als_u_df["features"].tolist(), dtype=np.float32) if not als_u_df.empty else np.zeros((0, als_rank), dtype=np.float32)
    als_u_row_map = {
        int(uid): r for r, uid in enumerate(als_u_df["customer_idx"].to_numpy(dtype=np.int32).tolist())
    }
    als_i_ids = als_i_df["article_id"].astype(str).tolist()
    als_i_mat = np.asarray(als_i_df["features"].tolist(), dtype=np.float32) if not als_i_df.empty else np.zeros((0, als_rank), dtype=np.float32)
    i_als_dense = np.zeros((n_items_dense, als_rank), dtype=np.float32)
    for r_i, aid in enumerate(als_i_ids):
        d_i = item_to_dense.get(aid, 0)
        if d_i > 0:
            i_als_dense[d_i] = als_i_mat[r_i]
    del als_u_df, als_i_df
    gc.collect()
    print(f"[Kaggle L4] Loaded Co-oc ({len(cooc_map):,} items) & ALS ({len(als_u_row_map):,} users).", flush=True)

    # Visual embeddings
    vis_matrix, _vis_loaded = _load_visual_embedding_matrix(
        paths["lakehouse"]["gold"]["visual_embeddings"],
        item_to_idx=item_to_dense,
        num_items=n_articles,
    )
    has_emb_item = (np.linalg.norm(vis_matrix, axis=1) > 1e-6)

    # Two-Tower model & catalog vectors on GPU
    tt_model, tt_vocab, _ = load_two_tower_checkpoint(Path("models/two_tower_best.pt"), device=device)
    tt_item_vecs_gpu = _encode_catalog_vectors(tt_model, tt_vocab, device=device)
    tt_pt_lut = torch.from_numpy(tt_vocab["item_ptype_arr"]).to(device=device, dtype=torch.long)
    tt_cl_lut = torch.from_numpy(tt_vocab["item_colour_arr"]).to(device=device, dtype=torch.long)

    age_to_idx = tt_vocab["age_to_idx"]
    age_idx_arr = np.asarray(
        [int(age_to_idx.get(b, 0)) for b in user_bucket_list], dtype=np.int64
    )

    # Unseen catalog (0 tx in weeks 0..104)
    first_seen_week = _scan_first_seen_weeks(Path(paths["lakehouse"]["silver"]["transactions"]), max_week=104)
    idx_to_aid = tt_vocab["idx_to_article_id"]
    unseen_idx_np = np.asarray(
        [idx for idx in range(1, int(tt_vocab["num_items"]) + 1) if first_seen_week.get(idx_to_aid[idx], 9999) >= target_week],
        dtype=np.int32,
    )
    unseen_t = torch.from_numpy(unseen_idx_np).to(device=device, dtype=torch.long)
    unseen_mat_t = tt_item_vecs_gpu[unseen_t].T if len(unseen_idx_np) > 0 else None
    print(f"[Kaggle L4] Two-Tower ready on {device}; unseen_items={len(unseen_idx_np):,}.", flush=True)

    # LightGBM L4 booster
    booster = lgb.Booster(model_file=str(paths["models"]["lgbm_ranker"]))
    if booster.feature_name() != list(FEATURE_COLUMNS):
        raise ValueError(f"Feature mismatch: {booster.feature_name()} != {list(FEATURE_COLUMNS)}")
    print(f"[Kaggle L4] Loaded LightGBM L4 ({booster.num_trees()} trees, 24 features).", flush=True)

    # 5. Partition target users into Group A (Pure Cold) vs Group B (Warm / ALS-Warm)
    pure_cold_uids: list[int] = []
    warm_uids: list[int] = []
    for uid in target_uids.tolist():
        if uid in users_with_hist or uid in als_u_row_map:
            warm_uids.append(uid)
        else:
            pure_cold_uids.append(uid)

    print(
        f"[Kaggle L4] User split: warm_or_als={len(warm_uids):,}, pure_cold={len(pure_cold_uids):,}.",
        flush=True,
    )

    all_preds: dict[int, str] = {}

    # 5A. Score Pure Cold users ONCE per unique (age_bucket, user_age)
    if pure_cold_uids:
        t_c0 = time.perf_counter()
        rep_by_key: dict[tuple[str, int], int] = {}
        for uid in pure_cold_uids:
            key = (user_bucket_list[uid], int(user_age_arr[uid]))
            if key not in rep_by_key:
                rep_by_key[key] = uid
        rep_uids = np.asarray(list(rep_by_key.values()), dtype=np.int32)
        empty_hist = hist_df.iloc[0:0]
        rep_preds = score_user_chunk_l4(
            rep_uids,
            empty_hist,
            target_week=target_week,
            cutoff_ord=cutoff_ord,
            ref_day_int=ref_day_int,
            item_to_dense=item_to_dense,
            item_meta=item_meta,
            item_s1w_lut=item_s1w_lut,
            item_s4w_lut=item_s4w_lut,
            item_price_lut=item_price_lut,
            emb_matrix=vis_matrix,
            has_emb_item=has_emb_item,
            user_age_arr=user_age_arr,
            user_bucket_list=user_bucket_list,
            age_idx_arr=age_idx_arr,
            global_pop=global_pop,
            age_pop_map=age_pop_map,
            cooc_map=cooc_map,
            als_u_row_map=als_u_row_map,
            als_u_mat_all=als_u_mat_all,
            als_i_ids=als_i_ids,
            als_i_mat=als_i_mat,
            i_als_dense=i_als_dense,
            tt_model=tt_model,
            tt_vocab=tt_vocab,
            tt_item_vecs_gpu=tt_item_vecs_gpu,
            tt_pt_lut=tt_pt_lut,
            tt_cl_lut=tt_cl_lut,
            unseen_idx_np=unseen_idx_np,
            unseen_t=unseen_t,
            unseen_mat_t=unseen_mat_t,
            booster=booster,
            device=device,
            decay_lambda=decay_lambda,
        )
        key_to_pred = {k: rep_preds[u] for k, u in rep_by_key.items()}
        for uid in pure_cold_uids:
            all_preds[uid] = key_to_pred[(user_bucket_list[uid], int(user_age_arr[uid]))]
        print(
            f"[Kaggle L4] Scored {len(pure_cold_uids):,} pure-cold users via {len(rep_uids)} unique "
            f"(age_bucket, age) groups in {time.perf_counter() - t_c0:.2f}s.",
            flush=True,
        )

    # 5B. Score Warm / ALS-Warm users in sorted chunks for fast O(log N) history slicing
    warm_sorted = np.sort(np.asarray(warm_uids, dtype=np.int32))
    n_warm = len(warm_sorted)
    n_chunks = (n_warm + args.chunk_size - 1) // args.chunk_size if n_warm > 0 else 0
    for c_i in range(n_chunks):
        t_ch = time.perf_counter()
        s_u = c_i * args.chunk_size
        e_u = min(s_u + args.chunk_size, n_warm)
        chunk_u = warm_sorted[s_u:e_u]

        # Contiguous slice in hist_df sorted by customer_idx
        lo = int(np.searchsorted(hist_uid_col, int(chunk_u[0]), side="left"))
        hi = int(np.searchsorted(hist_uid_col, int(chunk_u[-1]), side="right"))
        hist_slice = hist_df.iloc[lo:hi]
        if not hist_slice.empty:
            hist_slice = hist_slice[hist_slice["customer_idx"].isin(set(chunk_u.tolist()))]

        chunk_preds = score_user_chunk_l4(
            chunk_u,
            hist_slice,
            target_week=target_week,
            cutoff_ord=cutoff_ord,
            ref_day_int=ref_day_int,
            item_to_dense=item_to_dense,
            item_meta=item_meta,
            item_s1w_lut=item_s1w_lut,
            item_s4w_lut=item_s4w_lut,
            item_price_lut=item_price_lut,
            emb_matrix=vis_matrix,
            has_emb_item=has_emb_item,
            user_age_arr=user_age_arr,
            user_bucket_list=user_bucket_list,
            age_idx_arr=age_idx_arr,
            global_pop=global_pop,
            age_pop_map=age_pop_map,
            cooc_map=cooc_map,
            als_u_row_map=als_u_row_map,
            als_u_mat_all=als_u_mat_all,
            als_i_ids=als_i_ids,
            als_i_mat=als_i_mat,
            i_als_dense=i_als_dense,
            tt_model=tt_model,
            tt_vocab=tt_vocab,
            tt_item_vecs_gpu=tt_item_vecs_gpu,
            tt_pt_lut=tt_pt_lut,
            tt_cl_lut=tt_cl_lut,
            unseen_idx_np=unseen_idx_np,
            unseen_t=unseen_t,
            unseen_mat_t=unseen_mat_t,
            booster=booster,
            device=device,
            decay_lambda=decay_lambda,
        )
        all_preds.update(chunk_preds)
        elapsed_ch = time.perf_counter() - t_ch
        print(
            f"[Kaggle L4] Chunk {c_i + 1}/{n_chunks} ({len(chunk_u):,} users) done in {elapsed_ch:.2f}s "
            f"(total_done={len(all_preds):,}/{len(target_cids):,}).",
            flush=True,
        )

    # 6. Write CSV in exact sample_submission.csv order & compress to .zip
    t_w0 = time.perf_counter()
    pred_list = [all_preds[int(uid)] for uid in target_uids.tolist()]
    out_df = pd.DataFrame({"customer_id": target_cids, "prediction": pred_list})
    out_df.to_csv(csv_path, index=False)
    del out_df, pred_list, all_preds
    gc.collect()

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(csv_path, arcname="submission.csv")
    write_sec = time.perf_counter() - t_w0

    # 7. Strict verification
    ver = verify_submission_csv(
        csv_path=csv_path,
        sample_sub_path=sample_sub_path,
        expected_rows=len(target_cids),
    )

    total_sec = time.perf_counter() - t_start
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "L4_expanded_120 (models/lgbm_ranker.txt + models/two_tower_best.pt)",
        "target_week": target_week,
        "history_max_date": max_dt.isoformat(),
        "total_users": len(target_cids),
        "warm_or_als_users": len(warm_uids),
        "pure_cold_users": len(pure_cold_uids),
        "csv_path": str(csv_path).replace("\\", "/"),
        "csv_size_mb": round(csv_path.stat().st_size / (1024.0 * 1024.0), 2),
        "zip_path": str(zip_path).replace("\\", "/"),
        "zip_size_mb": round(zip_path.stat().st_size / (1024.0 * 1024.0), 2),
        "write_and_zip_sec": round(write_sec, 2),
        "total_runtime_sec": round(total_sec, 2),
        "verification": ver,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Kaggle L4] SUCCESS in {total_sec:.1f}s -> {zip_path} ({summary['zip_size_mb']} MB)", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
