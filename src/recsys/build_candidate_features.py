"""TASK-REC-03: Build Active-User Multi-Source Candidate Features (28 cols) + GPU Visual Affinity.

Reads Silver/Gold Delta snapshots via `read_delta_active_parquet()` (respecting `_delta_log`
tombstones without starting Spark), merges 4 candidate sources with diversity quotas, computes all
24 `FEATURE_COLUMNS` (including `als_score` and GPU `visual_affinity_score`), writes week-by-week
Parquet partitions (`target_week={w}/part-000.parquet`), exports `gold/item_features_latest.parquet`,
and reports `Candidate Recall@100` (overall + cold-start) + visual affinity sanity check.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.batch.b5_als_model import compute_als_topk_batch
from src.metrics.recsys_metrics import candidate_recall_at_k
from src.recsys.baselines import (
    compute_user_cooccurrence_candidates,
    compute_user_repurchase_candidates,
    fill_candidates_with_fallback,
    merge_candidate_sources_balanced,
)
from src.recsys.features_gpu import compute_visual_affinity_batch_numpy_or_torch
from src.recsys.lgbm_ranker import FEATURE_COLUMNS
from src.utils.config import get_model_config, get_paths_config
from src.utils.id_utils import (
    hm_week_num_to_date_range,
    normalize_article_id,
    validate_no_temporal_leakage,
)
from src.utils.seed import seed_everything


def read_delta_active_parquet(
    table_dir: str | Path,
    partition_filter: Mapping[str, Any] | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Read only active Parquet files from a Delta Lake table via `_delta_log` (respects `remove` tombstones)."""
    t_dir = Path(table_dir)
    log_dir = t_dir / "_delta_log"
    if not log_dir.exists():
        raise FileNotFoundError(f"Missing Delta transaction log directory: '{log_dir}'.")

    active_files: dict[str, dict[str, Any]] = {}
    start_version = -1

    # Handle Delta checkpoints if present
    last_ckpt_file = log_dir / "_last_checkpoint"
    if last_ckpt_file.exists():
        ckpt_meta = json.loads(last_ckpt_file.read_text(encoding="utf-8"))
        ckpt_ver = int(ckpt_meta["version"])
        ckpt_parquet = log_dir / f"{ckpt_ver:020d}.checkpoint.parquet"
        if ckpt_parquet.exists():
            start_version = ckpt_ver
            ckpt_df = pq.read_table(ckpt_parquet, columns=["add", "remove"]).to_pandas()
            for add_obj in ckpt_df["add"].dropna():
                path_val = str(add_obj["path"])
                pvals = add_obj.get("partitionValues") or {}
                if isinstance(pvals, list):
                    pvals = {k: v for k, v in pvals}
                active_files[path_val] = dict(pvals)
            for rem_obj in ckpt_df["remove"].dropna():
                active_files.pop(str(rem_obj["path"]), None)

    for json_file in sorted(log_dir.glob("*.json")):
        if not json_file.stem.isdigit():
            continue
        ver = int(json_file.stem)
        if ver <= start_version:
            continue
        for line in json_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if "add" in entry and entry["add"] is not None:
                add_e = entry["add"]
                active_files[str(add_e["path"])] = dict(add_e.get("partitionValues") or {})
            elif "remove" in entry and entry["remove"] is not None:
                active_files.pop(str(entry["remove"]["path"]), None)

    filter_str = {str(k): str(v) for k, v in (partition_filter or {}).items()}
    matched: list[tuple[Path, dict[str, Any]]] = []
    for rel_path, part_vals in sorted(active_files.items()):
        ok = True
        for fk, fv in filter_str.items():
            if str(part_vals.get(fk, "")) != fv:
                ok = False
                break
        if ok:
            matched.append((t_dir / rel_path, part_vals))

    if not matched:
        return pd.DataFrame(columns=list(columns) if columns else None)

    tables: list[pa.Table] = []
    for abs_path, part_vals in matched:
        schema = pq.read_schema(abs_path)
        file_cols = [c for c in columns if c in schema.names] if columns else None
        tbl = pq.read_table(abs_path, columns=file_cols)
        for pk, pv in part_vals.items():
            if columns and pk not in columns:
                continue
            if pk not in tbl.column_names:
                val: Any
                try:
                    val = int(pv)
                except (TypeError, ValueError):
                    val = str(pv)
                arr_type = pa.int32() if isinstance(val, int) else pa.string()
                tbl = tbl.append_column(pk, pa.array([val] * tbl.num_rows, type=arr_type))
        tables.append(tbl)

    combined = pa.concat_tables(tables, promote_options="default")
    return combined.to_pandas()


def resolve_candidate_features_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> dict[str, str]:
    """Resolve production vs isolated smoke-test paths for `TASK-REC-03` (Finding A03)."""
    prod_cf = str(paths["lakehouse"]["gold"]["candidate_features"])
    prod_latest = str(paths["lakehouse"]["gold"]["item_features_latest"])
    prod_report = str(Path(paths["reports"]["tables_dir"]) / "candidate_features_summary.json")

    if not smoke_test:
        return {
            "silver_articles": str(paths["lakehouse"]["silver"]["articles"]),
            "silver_customers": str(paths["lakehouse"]["silver"]["customers"]),
            "silver_transactions": str(paths["lakehouse"]["silver"]["transactions"]),
            "gold_popularity_global": str(paths["lakehouse"]["gold"]["popularity_global"]),
            "gold_popularity_age": str(paths["lakehouse"]["gold"]["popularity_age"]),
            "gold_cooccurrence_all": str(paths["lakehouse"]["gold"]["cooccurrence_all"]),
            "gold_als_user_factors": str(paths["lakehouse"]["gold"]["als_user_factors"]),
            "gold_als_item_factors": str(paths["lakehouse"]["gold"]["als_item_factors"]),
            "visual_embeddings": str(paths["lakehouse"]["gold"]["visual_embeddings"]),
            "gold_candidate_features": prod_cf,
            "gold_item_features_latest": prod_latest,
            "report_path": str(Path(output_override)) if output_override else prod_report,
        }

    smoke_base = str(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_cf = f"{smoke_base}/gold/candidate_features"
    smoke_latest = f"{smoke_base}/gold/item_features_latest.parquet"
    smoke_report = (
        str(Path(output_override))
        if output_override
        else f"{smoke_base}/reports/candidate_features_summary_smoke.json"
    )

    if Path(smoke_cf).resolve() == Path(prod_cf).resolve():
        raise ValueError("Safety violation (A03): smoke candidate_features cannot overwrite production.")
    if Path(smoke_latest).resolve() == Path(prod_latest).resolve():
        raise ValueError("Safety violation (A03): smoke item_features_latest cannot overwrite production.")
    if Path(smoke_report).resolve() == Path(prod_report).resolve():
        raise ValueError("Safety violation (A03): smoke summary report cannot overwrite production.")

    return {
        "silver_articles": str(paths["lakehouse"]["silver"]["articles"]),
        "silver_customers": str(paths["lakehouse"]["silver"]["customers"]),
        "silver_transactions": str(paths["lakehouse"]["silver"]["transactions"]),
        "gold_popularity_global": str(paths["lakehouse"]["gold"]["popularity_global"]),
        "gold_popularity_age": str(paths["lakehouse"]["gold"]["popularity_age"]),
        "gold_cooccurrence_all": str(paths["lakehouse"]["gold"]["cooccurrence_all"]),
        "gold_als_user_factors": f"{smoke_base}/gold/als_user_factors",
        "gold_als_item_factors": f"{smoke_base}/gold/als_item_factors",
        "visual_embeddings": str(paths["lakehouse"]["gold"]["visual_embeddings"]),
        "gold_candidate_features": smoke_cf,
        "gold_item_features_latest": smoke_latest,
        "report_path": smoke_report,
    }


def _read_tx_weeks_delta(
    tx_dir: str | Path,
    weeks: Sequence[int],
    columns: Sequence[str],
) -> pd.DataFrame:
    frames = [
        read_delta_active_parquet(tx_dir, partition_filter={"week_num": int(w)}, columns=columns)
        for w in weeks
    ]
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return pd.DataFrame(columns=list(columns))
    return pd.concat(non_empty, ignore_index=True)


def _export_item_features_latest(
    articles_df: pd.DataFrame,
    tx_dir: str | Path,
    out_path: Path,
    latest_week: int = 104,
) -> dict[str, Any]:
    """Export snapshot of all 105,542 items up to `latest_week` (<=104) for FastAPI Online Serving."""
    hist_weeks = list(range(max(0, latest_week - 15), latest_week + 1))
    tx_df = _read_tx_weeks_delta(tx_dir, hist_weeks, columns=["article_id", "price", "week_num"])
    if not tx_df.empty:
        tx_df["article_id"] = tx_df["article_id"].astype(str)
        global_med_price = float(tx_df["price"].median())
        price_map = tx_df.groupby("article_id")["price"].mean().to_dict()
        s1w_map = tx_df[tx_df["week_num"] == latest_week].groupby("article_id").size().to_dict()
        s4w_map = (
            tx_df[tx_df["week_num"] >= latest_week - 3].groupby("article_id").size().to_dict()
        )
    else:
        global_med_price = 0.025
        price_map, s1w_map, s4w_map = {}, {}, {}

    art_ids = [normalize_article_id(str(x)) for x in articles_df["article_id"].tolist()]
    s1w = np.asarray([int(s1w_map.get(a, 0)) for a in art_ids], dtype=np.int32)
    s4w = np.asarray([int(s4w_map.get(a, 0)) for a in art_ids], dtype=np.int32)
    trend = (s1w.astype(np.float32) / (s4w.astype(np.float32) / 4.0 + 1.0)).astype(np.float32)
    prices = np.asarray([float(price_map.get(a, global_med_price)) for a in art_ids], dtype=np.float32)

    out_df = pd.DataFrame(
        {
            "article_id": art_ids,
            "prod_name": articles_df["prod_name"].fillna("").astype(str).tolist(),
            "product_type_no": articles_df["product_type_no"].to_numpy(dtype=np.int32),
            "product_type_name": articles_df["product_type_name"].fillna("").astype(str).tolist(),
            "colour_group_code": articles_df["colour_group_code"].to_numpy(dtype=np.int32),
            "colour_group_name": articles_df["colour_group_name"].fillna("").astype(str).tolist(),
            "graphical_appearance_name": articles_df["graphical_appearance_name"].fillna("").astype(str).tolist(),
            "index_group_no": articles_df["index_group_no"].to_numpy(dtype=np.int32),
            "index_group_name": articles_df["index_group_name"].fillna("").astype(str).tolist(),
            "garment_group_no": articles_df["garment_group_no"].to_numpy(dtype=np.int32),
            "detector_class": articles_df["detector_class"].fillna("").astype(str).tolist(),
            "detail_desc": articles_df["detail_desc"].fillna("").astype(str).tolist(),
            "image_rel_path": articles_df["image_rel_path"].fillna("").astype(str).tolist(),
            "item_price": prices,
            "item_sales_1w": s1w,
            "item_sales_4w": s4w,
            "item_trend_ratio": trend,
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    return {
        "path": str(out_path).replace("\\", "/"),
        "num_items": len(out_df),
        "num_columns": len(out_df.columns),
        "latest_week": int(latest_week),
        "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
    }


def _build_week_candidate_features(
    w: int,
    io_paths: dict[str, str],
    item_to_dense: dict[str, int],
    item_meta: dict[str, np.ndarray],
    emb_matrix: np.ndarray,
    has_emb_item: np.ndarray,
    user_age_arr: np.ndarray,
    user_bucket_list: list[str],
    decay_lambda: float,
    rep_max_items: int,
    cand_pool_size: int,
    lookback_weeks: int = 16,
    limit_users: int | None = None,
) -> dict[str, Any]:
    t_w0 = time.perf_counter()
    w_start, _ = hm_week_num_to_date_range(w)
    cutoff_date = w_start - timedelta(days=1)
    cutoff_ord = cutoff_date.toordinal()

    # 1. Active users & ground truth in target_week = w
    gt_df = read_delta_active_parquet(
        io_paths["silver_transactions"],
        partition_filter={"week_num": int(w)},
        columns=["customer_idx", "article_id"],
    )
    if gt_df.empty:
        raise RuntimeError(f"No transactions found for target_week={w}.")
    gt_df["article_id"] = gt_df["article_id"].astype(str)
    gt_pairs_all: dict[int, set[str]] = defaultdict(set)
    for uid, aid in zip(gt_df["customer_idx"].to_numpy(dtype=np.int32), gt_df["article_id"]):
        gt_pairs_all[int(uid)].add(aid)
    active_users = sorted(gt_pairs_all.keys())
    if limit_users is not None and limit_users < len(active_users):
        active_users = active_users[: int(limit_users)]
    active_user_set = set(active_users)
    gt_pairs = {uid: gt_pairs_all[uid] for uid in active_users}
    u_to_row = {uid: idx for idx, uid in enumerate(active_users)}

    # 2. History transactions strictly < target_week (16w window)
    hist_weeks = [wk for wk in range(max(0, w - lookback_weeks), w)]
    hist_df = _read_tx_weeks_delta(
        io_paths["silver_transactions"],
        hist_weeks,
        columns=["t_dat", "customer_idx", "article_id", "price", "sales_channel_id", "week_num"],
    )
    if hist_df.empty:
        raise RuntimeError(f"No history transactions found strictly before target_week={w}.")

    hist_dates = pd.to_datetime(hist_df["t_dat"]).dt.date
    max_dt: date = hist_dates.max()
    validate_no_temporal_leakage(max_dt, w)

    hist_df["article_id"] = hist_df["article_id"].astype(str)
    hist_df["t_dat_ord"] = hist_dates.map(lambda d: d.toordinal()).to_numpy(dtype=np.int32)

    # Item-level 1w / 4w sales & historical mean price
    global_med_price = float(hist_df["price"].median())
    item_price_map = hist_df.groupby("article_id", sort=False)["price"].mean().to_dict()
    s1w_map = hist_df[hist_df["week_num"] == (w - 1)].groupby("article_id", sort=False).size().to_dict()
    s4w_map = hist_df[hist_df["week_num"] >= (w - 4)].groupby("article_id", sort=False).size().to_dict()

    # Cold-start items (< w history)
    hist_item_set = set(hist_df["article_id"].unique().tolist())

    # Filter history strictly to Active Users of week w
    hist_active = hist_df[hist_df["customer_idx"].isin(active_user_set)].copy()
    hist_active["article_dense"] = hist_active["article_id"].map(item_to_dense).fillna(0).astype(np.int32)
    hist_active["ptype_no"] = item_meta["product_type_no"][hist_active["article_dense"].to_numpy()]
    hist_active["colour_code"] = item_meta["colour_group_code"][hist_active["article_dense"].to_numpy()]

    del hist_df
    gc.collect()

    # User-level history stats
    user_avg_price = hist_active.groupby("customer_idx", sort=False)["price"].mean().to_dict()
    user_tx_16w = hist_active.groupby("customer_idx", sort=False).size().to_dict()
    user_tx_4w = (
        hist_active[hist_active["week_num"] >= (w - 4)]
        .groupby("customer_idx", sort=False)
        .size()
        .to_dict()
    )
    user_online_cnt = (
        hist_active[hist_active["sales_channel_id"] == 2]
        .groupby("customer_idx", sort=False)
        .size()
        .to_dict()
    )

    # User x Item counts and last purchase ordinal
    ui_grp = hist_active.groupby(["customer_idx", "article_dense"], sort=False).agg(
        cnt=("t_dat_ord", "size"),
        last_ord=("t_dat_ord", "max"),
    )
    ui_cnt_map: dict[tuple[int, int], int] = {}
    ui_days_map: dict[tuple[int, int], int] = {}
    for (uid, a_idx), row in zip(ui_grp.index, ui_grp.itertuples(index=False)):
        key = (int(uid), int(a_idx))
        ui_cnt_map[key] = int(row.cnt)
        ui_days_map[key] = min(999, max(0, cutoff_ord - int(row.last_ord)))

    # User x product_type and colour affinities
    upt_counts = hist_active.groupby(["customer_idx", "ptype_no"], sort=False).size().to_dict()
    ucol_counts = hist_active.groupby(["customer_idx", "colour_code"], sort=False).size().to_dict()

    # Recent-5 visual history per active user (only items with embeddings)
    n_active = len(active_users)
    user_recent_idx = np.zeros((n_active, 5), dtype=np.int32)
    user_recent_mask = np.zeros((n_active, 5), dtype=np.float32)

    hist_vis = hist_active[has_emb_item[hist_active["article_dense"].to_numpy()]].sort_values(
        ["customer_idx", "t_dat_ord", "article_id"], ascending=[True, False, True], kind="mergesort"
    )
    for uid, grp in hist_vis.groupby("customer_idx", sort=False):
        r_idx = u_to_row[int(uid)]
        items_5 = grp["article_dense"].head(5).to_numpy(dtype=np.int32)
        k_len = len(items_5)
        user_recent_idx[r_idx, :k_len] = items_5
        user_recent_mask[r_idx, :k_len] = 1.0

    # Repurchase & Co-occurrence candidates (8-week window matching L1)
    hist_8w = hist_active[hist_active["week_num"] >= (w - 8)][["customer_idx", "article_id", "t_dat"]]
    repurchase_map = compute_user_repurchase_candidates(
        hist_8w, target_week=w, decay_lambda=decay_lambda, max_items=rep_max_items
    )

    cooc_df = read_delta_active_parquet(
        io_paths["gold_cooccurrence_all"],
        partition_filter={"target_week": int(w)},
        columns=["article_id", "co_article_id", "cosine_score", "rank"],
    ).sort_values(["article_id", "rank"], kind="mergesort")
    cooc_map: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for aid, cid, sc in zip(cooc_df["article_id"], cooc_df["co_article_id"], cooc_df["cosine_score"]):
        cooc_map[str(aid)].append((str(cid), float(sc)))

    cooc_cand_map = compute_user_cooccurrence_candidates(
        hist_8w,
        cooc_map=cooc_map,
        target_week=w,
        decay_lambda=decay_lambda,
        recent_seed_items=10,
        max_items=cand_pool_size,
    )

    # Global & Age Popularity
    pop_g_df = read_delta_active_parquet(
        io_paths["gold_popularity_global"],
        partition_filter={"target_week": int(w)},
        columns=["article_id", "rank"],
    ).sort_values("rank", kind="mergesort")
    global_pop = [normalize_article_id(str(x)) for x in pop_g_df["article_id"].tolist()]

    pop_a_df = read_delta_active_parquet(
        io_paths["gold_popularity_age"],
        partition_filter={"target_week": int(w)},
        columns=["age_bucket", "article_id", "rank"],
    ).sort_values(["age_bucket", "rank"], kind="mergesort")
    age_pop_map: dict[str, list[str]] = defaultdict(list)
    for b, aid in zip(pop_a_df["age_bucket"], pop_a_df["article_id"]):
        age_pop_map[str(b)].append(normalize_article_id(str(aid)))

    # ALS Factors & Top-100 ALS candidates
    als_u_df = read_delta_active_parquet(
        io_paths["gold_als_user_factors"],
        partition_filter={"target_week": int(w)},
        columns=["customer_idx", "features"],
    )
    als_u_active = als_u_df[als_u_df["customer_idx"].isin(active_user_set)].reset_index(drop=True)
    als_i_df = read_delta_active_parquet(
        io_paths["gold_als_item_factors"],
        partition_filter={"target_week": int(w)},
        columns=["article_id", "features"],
    )

    als_rank = len(als_i_df["features"].iloc[0]) if not als_i_df.empty else 64
    u_als_dense = np.zeros((n_active, als_rank), dtype=np.float32)
    i_als_dense = np.zeros((len(item_meta["product_type_no"]), als_rank), dtype=np.float32)

    if not als_u_active.empty and not als_i_df.empty:
        u_ids_als = als_u_active["customer_idx"].to_numpy(dtype=np.int64)
        u_mat_als = np.asarray(als_u_active["features"].tolist(), dtype=np.float32)
        for row_i, uid in enumerate(u_ids_als):
            u_als_dense[u_to_row[int(uid)]] = u_mat_als[row_i]

        i_ids_als = als_i_df["article_id"].astype(str).tolist()
        i_mat_als = np.asarray(als_i_df["features"].tolist(), dtype=np.float32)
        for row_i, aid in enumerate(i_ids_als):
            d_idx = item_to_dense.get(aid, 0)
            if d_idx > 0:
                i_als_dense[d_idx] = i_mat_als[row_i]

        als_cand_map, _ = compute_als_topk_batch(
            user_ids=u_ids_als,
            user_factors=u_mat_als,
            item_ids=i_ids_als,
            item_factors=i_mat_als,
            top_k=cand_pool_size,
            batch_size=2048,
            device="cuda",
        )
    else:
        als_cand_map = {}

    del als_u_df, als_u_active, als_i_df, hist_active, hist_vis, hist_8w
    gc.collect()

    # Merge balanced candidates for all active users
    cand_article_ids: list[str] = []
    cand_user_ids: list[int] = []
    cand_user_rows: list[int] = []
    cand_labels: list[int] = []
    src_rep_ranks: list[int] = []
    src_cooc_ranks: list[int] = []
    src_age_ranks: list[int] = []
    src_als_ranks: list[int] = []
    src_counts: list[int] = []

    cold_start_users_gt: dict[int, set[str]] = {}
    cold_start_users_cands: dict[int, list[str]] = {}
    all_users_cands: dict[int, list[str]] = {}
    cold_item_total = 0
    cold_item_recalled = 0

    for uid in active_users:
        r_idx = u_to_row[uid]
        bucket = user_bucket_list[uid] if uid < len(user_bucket_list) else ""
        age_list = fill_candidates_with_fallback(
            age_pop_map.get(bucket, ()), global_pop, max_candidates=cand_pool_size
        )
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
        gt_set = gt_pairs[uid]
        user_cand_list: list[str] = []
        for row in merged:
            aid = str(row["article_id"])
            user_cand_list.append(aid)
            cand_article_ids.append(aid)
            cand_user_ids.append(uid)
            cand_user_rows.append(r_idx)
            cand_labels.append(1 if aid in gt_set else 0)
            src_rep_ranks.append(int(row["src_repurchase_rank"]))
            src_cooc_ranks.append(int(row["src_cooc_rank"]))
            src_age_ranks.append(int(row["src_age_pop_rank"]))
            src_als_ranks.append(int(row["src_als_rank"]))
            src_counts.append(int(row["src_count"]))

        all_users_cands[uid] = user_cand_list
        if uid not in user_tx_16w:
            cold_start_users_gt[uid] = gt_set
            cold_start_users_cands[uid] = user_cand_list
        cand_set = set(user_cand_list)
        for gt_item in gt_set:
            if gt_item not in hist_item_set:
                cold_item_total += 1
                if gt_item in cand_set:
                    cold_item_recalled += 1

    n_rows = len(cand_article_ids)
    u_rows_np = np.asarray(cand_user_rows, dtype=np.int32)
    u_ids_np = np.asarray(cand_user_ids, dtype=np.int32)
    a_dense_np = np.asarray([item_to_dense.get(aid, 0) for aid in cand_article_ids], dtype=np.int32)

    # Exact ALS dot product for all candidate pairs in chunks
    als_scores = np.zeros(n_rows, dtype=np.float32)
    for start in range(0, n_rows, 524_288):
        end = min(start + 524_288, n_rows)
        als_scores[start:end] = np.sum(
            u_als_dense[u_rows_np[start:end]] * i_als_dense[a_dense_np[start:end]], axis=1
        )

    # GPU visual affinity on RTX 4060
    vis_scores = compute_visual_affinity_batch_numpy_or_torch(
        item_embeddings=emb_matrix,
        user_recent_item_indices=user_recent_idx,
        user_recent_mask=user_recent_mask,
        candidate_user_rows=u_rows_np,
        candidate_item_indices=a_dense_np,
        batch_size=262_144,
        device="cuda",
    )

    # Remaining User x Item & Item & User features
    pt_arr = item_meta["product_type_no"][a_dense_np]
    col_arr = item_meta["colour_group_code"][a_dense_np]
    idx_arr = item_meta["index_group_no"][a_dense_np]
    garm_arr = item_meta["garment_group_no"][a_dense_np]

    n_items_dense = len(item_meta["product_type_no"])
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

    item_s1w_col = item_s1w_lut[a_dense_np]
    item_s4w_col = item_s4w_lut[a_dense_np]
    item_trend_col = (
        item_s1w_col.astype(np.float32) / (item_s4w_col.astype(np.float32) / 4.0 + 1.0)
    ).astype(np.float32)

    u_age_col = user_age_arr[u_ids_np]
    u_tx4w_lut = np.asarray([int(user_tx_4w.get(uid, 0)) for uid in active_users], dtype=np.int16)
    u_tx16w_lut = np.asarray([int(user_tx_16w.get(uid, 0)) for uid in active_users], dtype=np.int32)
    u_online_lut = np.asarray(
        [
            (float(user_online_cnt.get(uid, 0)) / float(user_tx_16w[uid]))
            if uid in user_tx_16w
            else 0.704
            for uid in active_users
        ],
        dtype=np.float32,
    )
    u_avg_p_lut = np.asarray(
        [float(user_avg_price.get(uid, np.nan)) for uid in active_users], dtype=np.float32
    )

    u_tx4w_col = u_tx4w_lut[u_rows_np]
    u_online_col = u_online_lut[u_rows_np]
    u_avg_p_col = u_avg_p_lut[u_rows_np]
    price_diff_col = np.where(
        np.isnan(u_avg_p_col), 0.0, item_price_lut[a_dense_np] - u_avg_p_col
    ).astype(np.float32)

    ui_cnt_col = np.asarray(
        [ui_cnt_map.get((int(u), int(a)), 0) for u, a in zip(u_ids_np.tolist(), a_dense_np.tolist())],
        dtype=np.int16,
    )
    ui_days_col = np.asarray(
        [ui_days_map.get((int(u), int(a)), 999) for u, a in zip(u_ids_np.tolist(), a_dense_np.tolist())],
        dtype=np.int16,
    )
    u_tot16_col = np.maximum(1, u_tx16w_lut[u_rows_np]).astype(np.float32)
    u_ptype_aff_col = (
        np.asarray(
            [upt_counts.get((int(u), int(p)), 0) for u, p in zip(u_ids_np.tolist(), pt_arr.tolist())],
            dtype=np.float32,
        )
        / u_tot16_col
    ).astype(np.float32)
    u_col_aff_col = (
        np.asarray(
            [ucol_counts.get((int(u), int(c)), 0) for u, c in zip(u_ids_np.tolist(), col_arr.tolist())],
            dtype=np.float32,
        )
        / u_tot16_col
    ).astype(np.float32)

    df_out = pd.DataFrame(
        {
            "target_week": np.full(n_rows, int(w), dtype=np.int16),
            "customer_idx": u_ids_np,
            "article_id": cand_article_ids,
            "label": np.asarray(cand_labels, dtype=np.int8),
            "src_repurchase_rank": np.asarray(src_rep_ranks, dtype=np.int16),
            "src_cooc_rank": np.asarray(src_cooc_ranks, dtype=np.int16),
            "src_age_pop_rank": np.asarray(src_age_ranks, dtype=np.int16),
            "src_als_rank": np.asarray(src_als_ranks, dtype=np.int16),
            "src_twotower_rank": np.full(n_rows, 999, dtype=np.int16),
            "src_count": np.asarray(src_counts, dtype=np.int8),
            "als_score": als_scores,
            "tt_score": np.zeros(n_rows, dtype=np.float32),
            "visual_affinity_score": vis_scores,
            "user_item_purchase_cnt": ui_cnt_col,
            "days_since_last_buy_item": ui_days_col,
            "user_ptype_affinity": u_ptype_aff_col,
            "user_colour_affinity": u_col_aff_col,
            "price_diff_user_avg": price_diff_col,
            "item_sales_1w": item_s1w_col,
            "item_sales_4w": item_s4w_col,
            "item_trend_ratio": item_trend_col,
            "user_age": u_age_col,
            "user_total_tx_4w": u_tx4w_col,
            "user_online_ratio": u_online_col,
            "product_type_no": pt_arr,
            "colour_group_code": col_arr,
            "index_group_no": idx_arr,
            "garment_group_no": garm_arr,
        }
    )

    expected_cols = ["target_week", "customer_idx", "article_id", "label"] + list(FEATURE_COLUMNS)
    assert list(df_out.columns) == expected_cols, f"Column mismatch: {list(df_out.columns)}"

    dup_cnt = int(df_out.duplicated(subset=["target_week", "customer_idx", "article_id"]).sum())
    if dup_cnt != 0:
        raise ValueError(f"Duplicate candidate keys found in week {w}: {dup_cnt}.")

    num_cols = [c for c in expected_cols if c != "article_id"]
    nan_inf_cnt = int(
        sum(
            int((~np.isfinite(df_out[c].to_numpy(dtype=np.float64))).sum())
            for c in num_cols
        )
    )
    if nan_inf_cnt != 0:
        raise ValueError(f"Non-finite feature values found in week {w}: {nan_inf_cnt}.")

    part_dir = Path(io_paths["gold_candidate_features"]) / f"target_week={int(w)}"
    part_dir.mkdir(parents=True, exist_ok=True)
    part_file = part_dir / "part-000.parquet"
    df_out.to_parquet(part_file, index=False)

    lbl_arr = df_out["label"].to_numpy()
    pos_mask = lbl_arr == 1
    neg_mask = lbl_arr == 0
    cand_recall = candidate_recall_at_k(gt_pairs, all_users_cands, k=cand_pool_size)
    cs_user_recall = (
        candidate_recall_at_k(cold_start_users_gt, cold_start_users_cands, k=cand_pool_size)
        if cold_start_users_gt
        else 0.0
    )

    week_summary = {
        "target_week": int(w),
        "active_users": n_active,
        "total_candidate_rows": n_rows,
        "avg_candidates_per_user": round(n_rows / float(max(1, n_active)), 3),
        "positive_rows": int(pos_mask.sum()),
        "positive_rate": round(float(pos_mask.mean()), 6),
        "max_feature_date_verified": max_dt.isoformat(),
        "duplicate_key_count": dup_cnt,
        "nan_or_inf_count": nan_inf_cnt,
        "candidate_recall_at_100": round(float(cand_recall), 6),
        "cold_start_users_count": len(cold_start_users_gt),
        "cold_start_users_cand_recall_at_100": round(float(cs_user_recall), 6),
        "cold_start_items_gt_occurrences": cold_item_total,
        "cold_start_items_cand_recall_at_100": round(
            cold_item_recalled / float(cold_item_total) if cold_item_total > 0 else 0.0, 6
        ),
        "visual_affinity_sanity": {
            "nonzero_ratio": round(float((vis_scores != 0.0).mean()), 6),
            "mean_label_1": round(float(vis_scores[pos_mask].mean()) if pos_mask.any() else 0.0, 6),
            "mean_label_0": round(float(vis_scores[neg_mask].mean()) if neg_mask.any() else 0.0, 6),
        },
        "parquet_size_mb": round(part_file.stat().st_size / (1024.0 * 1024.0), 3),
        "elapsed_sec": round(time.perf_counter() - t_w0, 3),
    }

    del df_out, als_scores, vis_scores, u_als_dense, i_als_dense
    gc.collect()
    return week_summary


def build_candidate_features_pipeline(
    target_weeks: list[int] | None = None,
    smoke_test: bool = False,
    output_override: str | None = None,
) -> dict[str, Any]:
    """Run TASK-REC-03 week-by-week candidate generation & 24-feature computation."""
    t_start = time.perf_counter()
    paths = get_paths_config()
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    rec_cfg = model_cfg["recsys"]
    decay_lambda = float(rec_cfg["popularity_decay_lambda"])
    rep_max_items = int(rec_cfg["repurchase_max_items"])
    cand_pool_size = int(rec_cfg.get("wp3_candidate_pool_size", rec_cfg["candidate_pool_size"]))
    lookback_weeks = int(rec_cfg["als"]["lookback_weeks"])

    weeks = target_weeks or ([103] if smoke_test else [100, 101, 102, 103, 104])
    io_paths = resolve_candidate_features_paths(
        paths, smoke_test=smoke_test, output_override=output_override
    )

    articles_df = read_delta_active_parquet(
        io_paths["silver_articles"],
        columns=[
            "article_id",
            "prod_name",
            "product_type_no",
            "product_type_name",
            "colour_group_code",
            "colour_group_name",
            "graphical_appearance_name",
            "index_group_no",
            "index_group_name",
            "garment_group_no",
            "detector_class",
            "detail_desc",
            "image_rel_path",
        ],
    ).sort_values("article_id", kind="mergesort").reset_index(drop=True)
    articles_df["article_id"] = articles_df["article_id"].astype(str)

    # Index 0 is reserved for unknown/missing-image fallback (all-zeros vector)
    n_art = len(articles_df)
    item_to_dense = {aid: idx + 1 for idx, aid in enumerate(articles_df["article_id"].tolist())}
    item_meta = {
        "product_type_no": np.concatenate(
            [np.zeros(1, dtype=np.int32), articles_df["product_type_no"].to_numpy(dtype=np.int32)]
        ),
        "colour_group_code": np.concatenate(
            [np.zeros(1, dtype=np.int32), articles_df["colour_group_code"].to_numpy(dtype=np.int32)]
        ),
        "index_group_no": np.concatenate(
            [np.zeros(1, dtype=np.int32), articles_df["index_group_no"].to_numpy(dtype=np.int32)]
        ),
        "garment_group_no": np.concatenate(
            [np.zeros(1, dtype=np.int32), articles_df["garment_group_no"].to_numpy(dtype=np.int32)]
        ),
    }

    emb_table = pq.read_table(io_paths["visual_embeddings"], columns=["article_id", "visual_emb"]).to_pandas()
    emb_dim = len(emb_table["visual_emb"].iloc[0])
    emb_matrix = np.zeros((n_art + 1, emb_dim), dtype=np.float32)
    has_emb_item = np.zeros(n_art + 1, dtype=bool)
    emb_vecs = np.stack(emb_table["visual_emb"].to_numpy()).astype(np.float32)
    for row_i, aid in enumerate(emb_table["article_id"].astype(str).tolist()):
        d_idx = item_to_dense.get(aid, 0)
        if d_idx > 0:
            emb_matrix[d_idx] = emb_vecs[row_i]
            has_emb_item[d_idx] = True
    del emb_table, emb_vecs
    gc.collect()

    cust_df = read_delta_active_parquet(
        io_paths["silver_customers"], columns=["customer_idx", "age", "age_bucket"]
    )
    max_uid = int(cust_df["customer_idx"].max())
    user_age_arr = np.full(max_uid + 1, 32, dtype=np.int16)
    user_bucket_list = [""] * (max_uid + 1)
    for uid, age_val, b_val in zip(
        cust_df["customer_idx"].to_numpy(dtype=np.int32),
        cust_df["age"].to_numpy(dtype=np.int16),
        cust_df["age_bucket"].astype(str).tolist(),
    ):
        user_age_arr[int(uid)] = int(age_val)
        user_bucket_list[int(uid)] = b_val
    del cust_df
    gc.collect()

    weeks_summary: dict[str, Any] = {}
    for w in weeks:
        print(f"[TASK-REC-03] Building candidate_features for target_week={w}...")
        w_sum = _build_week_candidate_features(
            w=w,
            io_paths=io_paths,
            item_to_dense=item_to_dense,
            item_meta=item_meta,
            emb_matrix=emb_matrix,
            has_emb_item=has_emb_item,
            user_age_arr=user_age_arr,
            user_bucket_list=user_bucket_list,
            decay_lambda=decay_lambda,
            rep_max_items=rep_max_items,
            cand_pool_size=cand_pool_size,
            lookback_weeks=lookback_weeks,
            limit_users=200 if smoke_test else None,
        )
        weeks_summary[str(w)] = w_sum
        print(
            f"  -> week {w}: {w_sum['total_candidate_rows']} rows, "
            f"CandRecall@100={w_sum['candidate_recall_at_100']:.6f}, "
            f"vis_mean(1/0)={w_sum['visual_affinity_sanity']['mean_label_1']}/{w_sum['visual_affinity_sanity']['mean_label_0']} "
            f"({w_sum['elapsed_sec']}s)"
        )

    latest_info = _export_item_features_latest(
        articles_df=articles_df,
        tx_dir=io_paths["silver_transactions"],
        out_path=Path(io_paths["gold_item_features_latest"]),
        latest_week=max(weeks) if smoke_test else 104,
    )

    report = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "feature_columns_count": len(FEATURE_COLUMNS),
        "total_columns": len(FEATURE_COLUMNS) + 4,
        "weeks": weeks_summary,
        "item_features_latest": latest_info,
    }
    out_p = Path(io_paths["report_path"])
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TASK-REC-03] Summary saved to {out_p}")
    return report


def refresh_item_features_latest_only(
    smoke_test: bool = False,
    output_override: str | None = None,
) -> dict[str, Any]:
    """Refresh only `gold/item_features_latest.parquet` without touching `gold/candidate_features/` or summary JSON."""
    paths = get_paths_config()
    io_paths = resolve_candidate_features_paths(
        paths, smoke_test=smoke_test, output_override=output_override
    )
    articles_df = read_delta_active_parquet(
        io_paths["silver_articles"],
        columns=[
            "article_id",
            "prod_name",
            "product_type_no",
            "product_type_name",
            "colour_group_code",
            "colour_group_name",
            "graphical_appearance_name",
            "index_group_no",
            "index_group_name",
            "garment_group_no",
            "detector_class",
            "detail_desc",
            "image_rel_path",
        ],
    ).sort_values("article_id", kind="mergesort").reset_index(drop=True)
    articles_df["article_id"] = articles_df["article_id"].astype(str)

    out_path = Path(output_override) if (output_override and not smoke_test) else Path(io_paths["gold_item_features_latest"])
    info = _export_item_features_latest(
        articles_df=articles_df,
        tx_dir=io_paths["silver_transactions"],
        out_path=out_path,
        latest_week=104,
    )
    print(f"[TASK-REC-03] Refreshed item_features_latest: {info}")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Gold candidate_features and item_features_latest.")
    parser.add_argument("--target-weeks", nargs="+", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--refresh-item-features-only", action="store_true")
    args = parser.parse_args()

    if args.refresh_item_features_only:
        refresh_item_features_latest_only(
            smoke_test=args.smoke_test,
            output_override=args.output,
        )
        return

    build_candidate_features_pipeline(
        target_weeks=args.target_weeks,
        smoke_test=args.smoke_test,
        output_override=args.output,
    )


if __name__ == "__main__":
    main()
