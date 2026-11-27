"""TASK-REC-05: Train Two-Tower Neural Retrieval (L4) & 3-Variant Cold-Start Ablation on RTX 4060.

Strictly enforces:
- Dense 1-based catalog vocabulary remapping for `product_type_no`, `colour_group_code`, and `age_bucket`.
- Dual-layer temporal zero-leakage: reads ONLY `week_num <= 102` (`t_dat <= 2020-09-08`) for training
  & history; strictly locks Final Test Week `104` out of Batch 4A; target-day causal histories satisfy
  `hist_t_dat < target_t_dat` (strictly earlier day).
- Fair 3-variant ablation (`id_only`, `id_plus_meta`, `id_meta_visual`) evaluated on Dev Week `103`
  across 3 slices: Full Catalog (`105,542`), Unseen Cold-Start Pool (`0` tx in weeks `<= 102`),
  and Merged 100-Candidate Pool (`WP-3 + Two-Tower`), plus `GATE-REC-2` check.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.metrics.recsys_metrics import candidate_recall_at_k, map_at_k, recall_at_k
from src.recsys.build_candidate_features import read_delta_active_parquet
from src.recsys.two_tower import (
    AblationMode,
    ItemTower,
    TwoTowerRetrievalModel,
    UserTower,
    compute_mixed_negative_infonce_loss,
)
from src.utils.config import get_model_config, get_paths_config
from src.utils.id_utils import normalize_article_id, validate_no_temporal_leakage
from src.utils.seed import seed_everything

AGE_BUCKET_LABELS: tuple[str, ...] = ("16-22", "23-30", "31-45", "46+")
ABLATION_MODES: tuple[AblationMode, ...] = ("id_only", "id_plus_meta", "id_meta_visual")


def resolve_two_tower_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
    model_override: str | None = None,
    fig_override: str | None = None,
) -> dict[str, Path]:
    """Resolve production vs isolated smoke-test artifact paths (Finding A03)."""
    prod_report = Path(paths["reports"]["tables_dir"]) / "two_tower_ablation.json"
    prod_model = Path("models/two_tower_best.pt")
    prod_fig = Path(paths["reports"]["figures_dir"]) / "two_tower_cold_start_ablation.png"

    base_io = {
        "silver_articles": Path(paths["lakehouse"]["silver"]["articles"]),
        "silver_customers": Path(paths["lakehouse"]["silver"]["customers"]),
        "silver_transactions": Path(paths["lakehouse"]["silver"]["transactions"]),
        "visual_embeddings": Path(paths["lakehouse"]["gold"]["visual_embeddings"]),
        "candidate_features_dir": Path(paths["lakehouse"]["gold"]["candidate_features"]),
        "candidate_summary": Path(paths["reports"]["tables_dir"]) / "candidate_features_summary.json",
    }

    if not smoke_test:
        return {
            **base_io,
            "report": Path(output_override) if output_override else prod_report,
            "model": Path(model_override) if model_override else prod_model,
            "figure": Path(fig_override) if fig_override else prod_fig,
        }

    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    out_report = (
        Path(output_override)
        if output_override
        else (smoke_base / "reports" / "two_tower_ablation_smoke.json")
    )
    out_model = (
        Path(model_override)
        if model_override
        else (smoke_base / "models" / "two_tower_best_smoke.pt")
    )
    out_fig = (
        Path(fig_override)
        if fig_override
        else (smoke_base / "reports" / "two_tower_cold_start_ablation_smoke.png")
    )

    if out_report.resolve() == prod_report.resolve():
        raise ValueError(f"Safety violation (A03): smoke report cannot overwrite '{prod_report}'.")
    if out_model.resolve() == prod_model.resolve():
        raise ValueError(f"Safety violation (A03): smoke model cannot overwrite '{prod_model}'.")
    if out_fig.resolve() == prod_fig.resolve():
        raise ValueError(f"Safety violation (A03): smoke figure cannot overwrite '{prod_fig}'.")

    return {
        **base_io,
        "report": out_report,
        "model": out_model,
        "figure": out_fig,
    }


def build_dense_catalog_vocab(articles_df: pd.DataFrame) -> dict[str, Any]:
    """Build deterministic 1-based dense vocabularies (`0` reserved for pad/unknown)."""
    df = articles_df.copy()
    df["article_id"] = [normalize_article_id(x) for x in df["article_id"].tolist()]
    df = df.sort_values("article_id", kind="mergesort").reset_index(drop=True)

    sorted_articles = df["article_id"].tolist()
    num_items = len(sorted_articles)
    item_to_idx: dict[str, int] = {aid: i + 1 for i, aid in enumerate(sorted_articles)}
    idx_to_article_id: list[str] = [""] + sorted_articles

    raw_ptypes = sorted({int(v) for v in df["product_type_no"].tolist()})
    raw_colours = sorted({int(v) for v in df["colour_group_code"].tolist()})
    ptype_to_idx: dict[int, int] = {code: i + 1 for i, code in enumerate(raw_ptypes)}
    colour_to_idx: dict[int, int] = {code: i + 1 for i, code in enumerate(raw_colours)}
    age_to_idx: dict[str, int] = {lbl: i + 1 for i, lbl in enumerate(AGE_BUCKET_LABELS)}

    item_ptype_arr = np.zeros(num_items + 1, dtype=np.int64)
    item_colour_arr = np.zeros(num_items + 1, dtype=np.int64)
    item_ptype_arr[1:] = np.asarray(
        [ptype_to_idx[int(v)] for v in df["product_type_no"].tolist()], dtype=np.int64
    )
    item_colour_arr[1:] = np.asarray(
        [colour_to_idx[int(v)] for v in df["colour_group_code"].tolist()], dtype=np.int64
    )

    return {
        "num_items": num_items,
        "num_product_types": len(ptype_to_idx),
        "num_colours": len(colour_to_idx),
        "num_age_buckets": len(age_to_idx),
        "item_to_idx": item_to_idx,
        "idx_to_article_id": idx_to_article_id,
        "ptype_to_idx": ptype_to_idx,
        "colour_to_idx": colour_to_idx,
        "age_to_idx": age_to_idx,
        "item_ptype_arr": item_ptype_arr,
        "item_colour_arr": item_colour_arr,
    }


def _load_visual_embedding_matrix(
    vis_path: Path,
    item_to_idx: dict[str, int],
    num_items: int,
) -> tuple[np.ndarray, int]:
    """Load frozen FashionSigLIP embeddings into a `(num_items + 1, D)` float32 lookup table."""
    tbl = pq.read_table(vis_path, columns=["article_id", "visual_emb"]).to_pandas()
    emb_dim = int(len(tbl["visual_emb"].iloc[0]))
    mat = np.zeros((num_items + 1, emb_dim), dtype=np.float32)
    vecs = np.stack(tbl["visual_emb"].to_numpy()).astype(np.float32)
    loaded = 0
    for row_i, raw_aid in enumerate(tbl["article_id"].astype(str).tolist()):
        idx = item_to_idx.get(raw_aid, 0)
        if idx > 0:
            mat[idx] = vecs[row_i]
            loaded += 1
    return mat, loaded


def _load_customer_age_idx(cust_dir: Path, age_to_idx: dict[str, int]) -> np.ndarray:
    cust_df = read_delta_active_parquet(cust_dir, columns=["customer_idx", "age_bucket"])
    max_uid = int(cust_df["customer_idx"].max())
    age_arr = np.zeros(max_uid + 1, dtype=np.int8)
    for uid, b_val in zip(
        cust_df["customer_idx"].to_numpy(dtype=np.int32),
        cust_df["age_bucket"].astype(str).tolist(),
    ):
        age_arr[int(uid)] = int(age_to_idx.get(b_val, 0))
    return age_arr


def _date_series_to_day_int(t_dat_series: pd.Series) -> np.ndarray:
    """Convert a pandas date/string/datetime series to integer epoch days."""
    dt = pd.to_datetime(t_dat_series)
    return (dt.to_numpy(dtype="datetime64[D]") - np.datetime64("1970-01-01", "D")).astype(np.int32)


def build_causal_training_samples(
    tx_df: pd.DataFrame,
    item_to_idx: dict[str, int],
    user_age_idx_arr: np.ndarray,
    train_week_min: int = 95,
    max_seq_len: int = 15,
    max_decay_days: int = 120,
    max_samples: int | None = None,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Build causal `(history < target_day, age, target_item)` samples sorted strictly earlier by day."""
    if tx_df.empty:
        return {
            "hist_items": np.zeros((0, max_seq_len), dtype=np.int32),
            "hist_days": np.zeros((0, max_seq_len), dtype=np.int16),
            "age_idx": np.zeros(0, dtype=np.int8),
            "target_item": np.zeros(0, dtype=np.int32),
            "num_with_history": np.int64(0),
            "num_empty_history": np.int64(0),
        }

    df = tx_df[["customer_idx", "article_id", "t_dat", "week_num"]].copy()
    df["article_id"] = df["article_id"].astype(str)
    df["item_idx"] = df["article_id"].map(item_to_idx).fillna(0).astype(np.int32)
    df = df[df["item_idx"] > 0]
    df["day_int"] = _date_series_to_day_int(df["t_dat"])
    # Deduplicate multiple purchases of the same item by a customer on the exact same calendar day
    df = df.drop_duplicates(subset=["customer_idx", "day_int", "item_idx"], keep="last")
    df = df.sort_values(["customer_idx", "day_int", "item_idx"], kind="mergesort").reset_index(drop=True)

    uids = df["customer_idx"].to_numpy(dtype=np.int32)
    days = df["day_int"].to_numpy(dtype=np.int32)
    weeks = df["week_num"].to_numpy(dtype=np.int16)
    items = df["item_idx"].to_numpy(dtype=np.int32)

    n_total = len(uids)
    is_target = weeks >= int(train_week_min)
    m_total = int(is_target.sum())

    hist_items = np.zeros((m_total, max_seq_len), dtype=np.int32)
    hist_days = np.zeros((m_total, max_seq_len), dtype=np.int16)
    age_idx_out = np.zeros(m_total, dtype=np.int8)
    target_item_out = np.zeros(m_total, dtype=np.int32)

    n_with_hist = 0
    n_empty_hist = 0
    out_ptr = 0
    max_uid_len = len(user_age_idx_arr)

    i = 0
    while i < n_total:
        cur_u = int(uids[i])
        u_end = i + 1
        while u_end < n_total and int(uids[u_end]) == cur_u:
            u_end += 1

        u_age = int(user_age_idx_arr[cur_u]) if 0 <= cur_u < max_uid_len else 0
        # Prior history buffer for this user: stores chronological (day_int, item_idx)
        prior_end = i

        j = i
        while j < u_end:
            cur_day = int(days[j])
            day_end = j + 1
            while day_end < u_end and int(days[day_end]) == cur_day:
                day_end += 1

            # Build shared strictly-earlier history slice for all targets on `cur_day`
            hist_len = prior_end - i
            if hist_len > 0:
                take_n = min(max_seq_len, hist_len)
                slice_start = prior_end - take_n
                # Reverse order so index 0 is the most recent prior purchase
                seq_items = items[slice_start:prior_end][::-1]
                seq_days = np.clip(cur_day - days[slice_start:prior_end][::-1], 0, max_decay_days).astype(
                    np.int16
                )
            else:
                take_n = 0
                seq_items = None
                seq_days = None

            for k in range(j, day_end):
                if weeks[k] >= int(train_week_min):
                    if take_n > 0:
                        hist_items[out_ptr, :take_n] = seq_items
                        hist_days[out_ptr, :take_n] = seq_days
                        n_with_hist += 1
                    else:
                        n_empty_hist += 1
                    age_idx_out[out_ptr] = u_age
                    target_item_out[out_ptr] = items[k]
                    out_ptr += 1

            prior_end = day_end
            j = day_end

        i = u_end

    assert out_ptr == m_total, f"Expected {m_total} causal samples, got {out_ptr}."

    if max_samples is not None and m_total > int(max_samples):
        rng = np.random.default_rng(seed)
        chosen = rng.choice(m_total, size=int(max_samples), replace=False)
        chosen.sort()
        hist_items = hist_items[chosen]
        hist_days = hist_days[chosen]
        age_idx_out = age_idx_out[chosen]
        target_item_out = target_item_out[chosen]
        n_with_hist = int((hist_items[:, 0] > 0).sum())
        n_empty_hist = len(target_item_out) - n_with_hist

    return {
        "hist_items": hist_items,
        "hist_days": hist_days,
        "age_idx": age_idx_out,
        "target_item": target_item_out,
        "num_with_history": np.int64(n_with_hist),
        "num_empty_history": np.int64(n_empty_hist),
    }


def _build_eval_user_histories(
    eval_users: np.ndarray,
    tx_hist_df: pd.DataFrame,
    item_to_idx: dict[str, int],
    user_age_idx_arr: np.ndarray,
    ref_day_int: int,
    max_seq_len: int = 15,
    max_decay_days: int = 120,
) -> dict[str, Any]:
    """Build strictly pre-Dev (`week_num <= 102`) user sequences for all Dev 103 active users."""
    n_users = len(eval_users)
    user_to_row = {int(u): idx for idx, u in enumerate(eval_users.tolist())}

    hist_items = np.zeros((n_users, max_seq_len), dtype=np.int32)
    hist_days = np.zeros((n_users, max_seq_len), dtype=np.int16)
    max_uid_len = len(user_age_idx_arr)
    age_idx = np.asarray(
        [int(user_age_idx_arr[int(u)]) if 0 <= int(u) < max_uid_len else 0 for u in eval_users],
        dtype=np.int64,
    )

    df = tx_hist_df[tx_hist_df["customer_idx"].isin(user_to_row)].copy()
    if not df.empty:
        df["item_idx"] = df["article_id"].astype(str).map(item_to_idx).fillna(0).astype(np.int32)
        df = df[df["item_idx"] > 0]
        df["day_int"] = _date_series_to_day_int(df["t_dat"])
        df = df.drop_duplicates(subset=["customer_idx", "day_int", "item_idx"], keep="last")
        df = df.sort_values(["customer_idx", "day_int", "item_idx"], kind="mergesort")

        uids = df["customer_idx"].to_numpy(dtype=np.int32)
        days = df["day_int"].to_numpy(dtype=np.int32)
        items = df["item_idx"].to_numpy(dtype=np.int32)

        i = 0
        n_rows = len(uids)
        while i < n_rows:
            cur_u = int(uids[i])
            end = i + 1
            while end < n_rows and int(uids[end]) == cur_u:
                end += 1
            r = user_to_row[cur_u]
            take_n = min(max_seq_len, end - i)
            slice_start = end - take_n
            hist_items[r, :take_n] = items[slice_start:end][::-1]
            hist_days[r, :take_n] = np.clip(
                ref_day_int - days[slice_start:end][::-1], 0, max_decay_days
            ).astype(np.int16)
            i = end

    warm_mask = hist_items[:, 0] > 0
    return {
        "hist_items": hist_items,
        "hist_days": hist_days,
        "age_idx": age_idx,
        "warm_mask": warm_mask,
    }


def _load_eval_ground_truth(tx_dir: Path, eval_week: int) -> dict[int, list[str]]:
    df = read_delta_active_parquet(
        tx_dir, partition_filter={"week_num": int(eval_week)}, columns=["customer_idx", "article_id"]
    )
    gt: dict[int, list[str]] = defaultdict(list)
    for uid, aid in zip(df["customer_idx"].to_numpy(dtype=np.int32), df["article_id"].astype(str).tolist()):
        gt[int(uid)].append(normalize_article_id(aid))
    return {u: list(dict.fromkeys(items)) for u, items in gt.items()}


def _train_single_variant(
    mode: AblationMode,
    samples: dict[str, np.ndarray],
    vocab: dict[str, Any],
    vis_matrix: np.ndarray,
    trained_item_pool_idx: np.ndarray,
    tt_cfg: dict[str, Any],
    seed: int,
    device: torch.device,
    epochs_override: int | None = None,
) -> tuple[TwoTowerRetrievalModel, dict[str, Any]]:
    """Train one Two-Tower ablation variant fairly under the exact same setup."""
    seed_everything(seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    embed_dim = int(tt_cfg.get("embed_dim", 64))
    num_heads = int(tt_cfg.get("num_heads", 2))
    max_seq_len = int(tt_cfg.get("max_seq_len", 15))
    temperature = float(tt_cfg.get("temperature", 0.05))
    batch_size = int(tt_cfg.get("batch_size", 512))
    lr = float(tt_cfg.get("learning_rate", 1e-3))
    weight_decay = float(tt_cfg.get("weight_decay", 1e-4))
    epochs = int(epochs_override if epochs_override is not None else tt_cfg.get("epochs", 5))
    id_dropout = float(tt_cfg.get("id_dropout_prob", 0.20))
    decay_lambda = float(tt_cfg.get("decay_lambda_days", 0.03))
    num_rand_neg = int(tt_cfg.get("num_random_negatives", 512))

    vis_tensor = torch.from_numpy(vis_matrix) if mode == "id_meta_visual" else None
    item_tower = ItemTower(
        num_items=int(vocab["num_items"]),
        num_product_types=int(vocab["num_product_types"]),
        num_colours=int(vocab["num_colours"]),
        visual_embeddings=vis_tensor,
        embed_dim=embed_dim,
        mode=mode,
        id_dropout_prob=id_dropout,
    )
    user_tower = UserTower(
        embed_dim=embed_dim,
        num_age_buckets=int(vocab["num_age_buckets"]),
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        decay_lambda=decay_lambda,
    )
    model = TwoTowerRetrievalModel(item_tower=item_tower, user_tower=user_tower, temperature=temperature).to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay
    )

    hist_items_cpu = torch.from_numpy(samples["hist_items"]).long()
    hist_days_cpu = torch.from_numpy(samples["hist_days"])
    age_cpu = torch.from_numpy(samples["age_idx"]).long()
    target_cpu = torch.from_numpy(samples["target_item"]).long()

    item_ptype_gpu = torch.from_numpy(vocab["item_ptype_arr"]).to(device=device, dtype=torch.long)
    item_colour_gpu = torch.from_numpy(vocab["item_colour_arr"]).to(device=device, dtype=torch.long)
    neg_pool_gpu = torch.from_numpy(trained_item_pool_idx).to(device=device, dtype=torch.long)
    n_neg_pool = int(neg_pool_gpu.shape[0])

    n_samples = int(target_cpu.shape[0])
    steps_per_epoch = max(1, (n_samples + batch_size - 1) // batch_size)
    total_steps = max(1, steps_per_epoch * epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.perf_counter()
    epoch_losses: list[float] = []
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    model.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_samples, generator=gen)
        running_loss = 0.0
        n_batches = 0
        for start in range(0, n_samples, batch_size):
            b_idx = perm[start : start + batch_size]
            b_hist = hist_items_cpu[b_idx].to(device, non_blocking=True)
            b_days = hist_days_cpu[b_idx].to(device=device, dtype=torch.float32, non_blocking=True)
            b_age = age_cpu[b_idx].to(device, non_blocking=True)
            b_pos = target_cpu[b_idx].to(device, non_blocking=True)

            b_hist_pt = item_ptype_gpu[b_hist]
            b_hist_cl = item_colour_gpu[b_hist]
            b_pad = b_hist == 0
            b_pos_pt = item_ptype_gpu[b_pos]
            b_pos_cl = item_colour_gpu[b_pos]

            if num_rand_neg > 0 and n_neg_pool > 0:
                rand_pos = torch.randint(0, n_neg_pool, (num_rand_neg,), device=device)
                b_neg = neg_pool_gpu[rand_pos]
                b_neg_pt = item_ptype_gpu[b_neg]
                b_neg_cl = item_colour_gpu[b_neg]
            else:
                b_neg = None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                u_vecs = model.encode_users(
                    b_hist, b_hist_pt, b_hist_cl, b_pad, b_age, hist_decay_days=b_days
                )
                pos_vecs = model.item_tower(b_pos, b_pos_pt, b_pos_cl)
                neg_vecs = (
                    model.item_tower(b_neg, b_neg_pt, b_neg_cl) if b_neg is not None else None
                )
            loss = compute_mixed_negative_infonce_loss(
                user_vecs=u_vecs,
                pos_item_vecs=pos_vecs,
                pos_item_ids=b_pos,
                rand_neg_vecs=neg_vecs,
                rand_neg_ids=b_neg,
                temperature=temperature,
            )

            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite loss encountered in variant '{mode}' at epoch {ep}.")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1

        mean_loss = running_loss / max(1, n_batches)
        epoch_losses.append(round(mean_loss, 6))
        print(f"    [Epoch {ep}/{epochs}] loss={mean_loss:.6f}")

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )
    train_sec = round(time.perf_counter() - t0, 3)

    if device.type == "cuda" and peak_vram_mb > 3000.0:
        raise RuntimeError(f"VRAM budget exceeded for '{mode}': {peak_vram_mb} MB > 3000 MB.")

    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    total_params = int(sum(p.numel() for p in model.parameters()))
    return model, {
        "mode": mode,
        "epochs": epochs,
        "train_samples": n_samples,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "epoch_losses": epoch_losses,
        "final_loss": epoch_losses[-1] if epoch_losses else 0.0,
        "peak_vram_mb": peak_vram_mb,
        "train_sec": train_sec,
    }


def _score_and_topk_users(
    model: TwoTowerRetrievalModel,
    eval_users: np.ndarray,
    eval_hist: dict[str, Any],
    vocab: dict[str, Any],
    item_vecs_gpu: torch.Tensor,
    unseen_item_indices: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
    top_k: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(top100_full_idx, top100_unseen_idx)` arrays aligned with `eval_users`."""
    model.eval()
    item_ptype_gpu = torch.from_numpy(vocab["item_ptype_arr"]).to(device=device, dtype=torch.long)
    item_colour_gpu = torch.from_numpy(vocab["item_colour_arr"]).to(device=device, dtype=torch.long)

    full_item_t = item_vecs_gpu[1:].T  # (D, num_items)
    unseen_t_idx = torch.from_numpy(unseen_item_indices).to(device=device, dtype=torch.long)
    unseen_item_t = item_vecs_gpu[unseen_t_idx].T  # (D, num_unseen)
    k_full = min(int(top_k), int(full_item_t.shape[1]))
    k_unseen = min(int(top_k), int(unseen_t_idx.shape[0]))

    n_users = len(eval_users)
    top_full_out = np.zeros((n_users, k_full), dtype=np.int32)
    top_unseen_out = np.zeros((n_users, k_unseen), dtype=np.int32)

    hist_items_cpu = torch.from_numpy(eval_hist["hist_items"]).long()
    hist_days_cpu = torch.from_numpy(eval_hist["hist_days"])
    age_cpu = torch.from_numpy(eval_hist["age_idx"]).long()

    with torch.no_grad():
        for start in range(0, n_users, batch_size):
            end = min(start + batch_size, n_users)
            bh = hist_items_cpu[start:end].to(device)
            bd = hist_days_cpu[start:end].to(device=device, dtype=torch.float32)
            ba = age_cpu[start:end].to(device)
            u_vec = model.encode_users(
                bh, item_ptype_gpu[bh], item_colour_gpu[bh], bh == 0, ba, hist_decay_days=bd
            ).float()

            full_scores = u_vec @ full_item_t
            _, full_top = torch.topk(full_scores, k=k_full, dim=1)
            top_full_out[start:end] = (full_top + 1).cpu().numpy().astype(np.int32)

            if k_unseen > 0:
                unseen_scores = u_vec @ unseen_item_t
                _, u_pos = torch.topk(unseen_scores, k=k_unseen, dim=1)
                top_unseen_out[start:end] = unseen_t_idx[u_pos].cpu().numpy().astype(np.int32)

    return top_full_out, top_unseen_out


def _merge_ordered_unique_cap(
    wp3_items: Sequence[str],
    gen_items: Sequence[str],
    unseen_items: Sequence[str],
    wp3_take: int,
    gen_quota: int,
    unseen_quota: int,
    max_candidates: int = 100,
) -> list[str]:
    """Merge WP-3 head with Two-Tower general & unseen items while preserving <= max_candidates cap."""
    out: list[str] = []
    seen: set[str] = set()
    for it in wp3_items[:wp3_take]:
        if it not in seen:
            seen.add(it)
            out.append(it)

    if gen_quota > 0:
        added = 0
        for it in gen_items:
            if added >= gen_quota or len(out) >= max_candidates:
                break
            if it not in seen:
                seen.add(it)
                out.append(it)
                added += 1

    if unseen_quota > 0:
        added = 0
        for it in unseen_items:
            if added >= unseen_quota or len(out) >= max_candidates:
                break
            if it not in seen:
                seen.add(it)
                out.append(it)
                added += 1

    # Backfill if either source fell short of quota due to duplicates
    if len(out) < max_candidates:
        for seq in (gen_items, wp3_items, unseen_items):
            for it in seq:
                if len(out) >= max_candidates:
                    break
                if it not in seen:
                    seen.add(it)
                    out.append(it)
            if len(out) >= max_candidates:
                break
    return out[:max_candidates]


def _evaluate_variant_slices(
    mode: AblationMode,
    model: TwoTowerRetrievalModel,
    eval_users: np.ndarray,
    eval_hist: dict[str, Any],
    gt_dev: dict[int, list[str]],
    vocab: dict[str, Any],
    trained_16w_item_mask: np.ndarray,
    unseen_all_time_set: set[str],
    unseen_item_indices: np.ndarray,
    wp3_ordered_by_user: dict[int, list[str]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate one Two-Tower variant on Slice A (Full), Slice B (Unseen), and Slice C (Merged)."""
    idx_to_aid = vocab["idx_to_article_id"]
    num_items = int(vocab["num_items"])

    all_item_idx = torch.arange(num_items + 1, dtype=torch.long, device=device)
    all_pt_idx = torch.from_numpy(vocab["item_ptype_arr"]).to(device=device, dtype=torch.long)
    all_cl_idx = torch.from_numpy(vocab["item_colour_arr"]).to(device=device, dtype=torch.long)

    # Apply OOV + metadata/visual path to every item never trained in weeks 87..102 for content-aware modes
    if mode in ("id_plus_meta", "id_meta_visual"):
        cold_mask_np = ~trained_16w_item_mask
        cold_mask_np[0] = False
        cold_mask_t = torch.from_numpy(cold_mask_np).to(device=device, dtype=torch.bool)
    else:
        cold_mask_t = None

    item_vecs = model.encode_all_items(
        all_item_idx, all_pt_idx, all_cl_idx, is_cold_start_mask=cold_mask_t, batch_size=4096
    )
    if not bool(torch.isfinite(item_vecs).all()):
        raise FloatingPointError(f"Non-finite item embeddings generated in variant '{mode}'.")

    top_full_idx, top_unseen_idx = _score_and_topk_users(
        model=model,
        eval_users=eval_users,
        eval_hist=eval_hist,
        vocab=vocab,
        item_vecs_gpu=item_vecs,
        unseen_item_indices=unseen_item_indices,
        device=device,
    )

    # Build predictions dictionaries & cold-start pair evaluation
    preds_full: dict[int, list[str]] = {}
    preds_unseen: dict[int, list[str]] = {}
    warm_gt: dict[int, list[str]] = {}
    cold_gt: dict[int, list[str]] = {}
    warm_mask = eval_hist["warm_mask"]

    cold_total_pairs = 0
    slice_a_cold_hits = 0
    slice_b_hits_20 = 0
    slice_b_hits_50 = 0
    slice_b_hits_100 = 0
    slice_b_rr_sum = 0.0
    cold_buyer_gt: dict[int, list[str]] = {}

    for row_i, u in enumerate(eval_users.tolist()):
        full_cands = [idx_to_aid[idx] for idx in top_full_idx[row_i].tolist()]
        unseen_cands = [idx_to_aid[idx] for idx in top_unseen_idx[row_i].tolist()]
        preds_full[u] = full_cands
        preds_unseen[u] = unseen_cands

        u_gt = gt_dev[u]
        if bool(warm_mask[row_i]):
            warm_gt[u] = u_gt
        else:
            cold_gt[u] = u_gt

        u_cold_gt = [a for a in u_gt if a in unseen_all_time_set]
        if u_cold_gt:
            cold_buyer_gt[u] = u_cold_gt
            full_set_100 = set(full_cands[:100])
            unseen_rank_map = {aid: r for r, aid in enumerate(unseen_cands[:100], start=1)}
            for aid in u_cold_gt:
                cold_total_pairs += 1
                if aid in full_set_100:
                    slice_a_cold_hits += 1
                r = unseen_rank_map.get(aid)
                if r is not None:
                    slice_b_hits_100 += 1
                    slice_b_rr_sum += 1.0 / float(r)
                    if r <= 50:
                        slice_b_hits_50 += 1
                    if r <= 20:
                        slice_b_hits_20 += 1

    slice_a = {
        "num_eval_users": len(eval_users),
        "full_catalog_cand_recall_at_100": round(float(candidate_recall_at_k(gt_dev, preds_full, k=100)), 6),
        "full_catalog_map_at_12": round(float(map_at_k(gt_dev, preds_full, k=12)), 6),
        "full_catalog_recall_at_12": round(
            float(np.mean([recall_at_k(gt_dev[u], preds_full[u], k=12) for u in gt_dev])), 6
        ),
        "full_catalog_cold_start_item_recall_at_100": round(
            slice_a_cold_hits / float(max(1, cold_total_pairs)), 6
        ),
        "cold_start_pairs_count": cold_total_pairs,
        "warm_16w_users": {
            "num_users": len(warm_gt),
            "cand_recall_at_100": round(
                float(candidate_recall_at_k(warm_gt, preds_full, k=100)) if warm_gt else 0.0, 6
            ),
            "map_at_12": round(float(map_at_k(warm_gt, preds_full, k=12)) if warm_gt else 0.0, 6),
        },
        "cold_dormant_16w_users": {
            "num_users": len(cold_gt),
            "cand_recall_at_100": round(
                float(candidate_recall_at_k(cold_gt, preds_full, k=100)) if cold_gt else 0.0, 6
            ),
            "map_at_12": round(float(map_at_k(cold_gt, preds_full, k=12)) if cold_gt else 0.0, 6),
        },
    }

    denom_pairs = float(max(1, cold_total_pairs))
    n_unseen_pool = int(len(unseen_item_indices))
    slice_b = {
        "unseen_catalog_size": n_unseen_pool,
        "cold_start_pairs_count": cold_total_pairs,
        "cold_start_buyers_count": len(cold_buyer_gt),
        "random_baseline_recall_at_100": round(min(1.0, 100.0 / float(max(1, n_unseen_pool))), 6),
        "unseen_pool_recall_at_20": round(slice_b_hits_20 / denom_pairs, 6),
        "unseen_pool_recall_at_50": round(slice_b_hits_50 / denom_pairs, 6),
        "unseen_pool_recall_at_100": round(slice_b_hits_100 / denom_pairs, 6),
        "unseen_pool_mrr_at_100": round(slice_b_rr_sum / denom_pairs, 6),
        "unseen_pool_user_recall_at_100": round(
            float(candidate_recall_at_k(cold_buyer_gt, preds_unseen, k=100)) if cold_buyer_gt else 0.0,
            6,
        ),
    }

    # Slice C: Merged 100-Candidate Pool Simulation (WP-3 Pool + Two-Tower)
    policies = {
        "wp3_85_plus_tt15_general": (85, 15, 0),
        "wp3_85_plus_tt15_unseen": (85, 0, 15),
        "wp3_80_plus_tt10_gen_tt10_unseen": (80, 10, 10),
    }
    slice_c: dict[str, Any] = {}
    for p_name, (w_take, g_q, u_q) in policies.items():
        merged_preds: dict[int, list[str]] = {}
        cold_hits = 0
        for u in eval_users.tolist():
            wp3_list = wp3_ordered_by_user.get(u, [])
            if wp3_list:
                m_cands = _merge_ordered_unique_cap(
                    wp3_list, preds_full[u], preds_unseen[u], w_take, g_q, u_q, max_candidates=100
                )
            else:
                m_cands = preds_full[u][:100]
            merged_preds[u] = m_cands
            if u in cold_buyer_gt:
                m_set = set(m_cands)
                for aid in cold_buyer_gt[u]:
                    if aid in m_set:
                        cold_hits += 1

        slice_c[p_name] = {
            "merged_overall_cand_recall_at_100": round(
                float(candidate_recall_at_k(gt_dev, merged_preds, k=100)), 6
            ),
            "merged_cold_start_item_recall_at_100": round(cold_hits / denom_pairs, 6),
        }

    return {
        "slice_a_full_catalog": slice_a,
        "slice_b_unseen_cold_pool": slice_b,
        "slice_c_merged_100_pool": slice_c,
    }


def evaluate_gate_rec2(
    id_meta_visual_metrics: dict[str, Any],
    id_only_metrics: dict[str, Any],
    wp3_baseline_overall_recall: float,
    wp3_baseline_cold_recall: float = 0.0,
    min_overall_gain: float = 0.015,
    min_cold_gain: float = 0.030,
) -> dict[str, Any]:
    """Evaluate `GATE-REC-2` decision criteria per `MASTER_PLAN.md` Section 3."""
    slice_c = id_meta_visual_metrics["slice_c_merged_100_pool"]
    best_overall_policy = max(
        slice_c, key=lambda p: slice_c[p]["merged_overall_cand_recall_at_100"]
    )
    best_cold_policy = max(
        slice_c, key=lambda p: slice_c[p]["merged_cold_start_item_recall_at_100"]
    )

    best_overall_val = float(slice_c[best_overall_policy]["merged_overall_cand_recall_at_100"])
    best_cold_val = float(slice_c[best_cold_policy]["merged_cold_start_item_recall_at_100"])
    overall_gain = round(best_overall_val - float(wp3_baseline_overall_recall), 6)
    cold_gain = round(best_cold_val - float(wp3_baseline_cold_recall), 6)

    vis_unseen_r100 = float(
        id_meta_visual_metrics["slice_b_unseen_cold_pool"]["unseen_pool_recall_at_100"]
    )
    id_only_unseen_r100 = float(
        id_only_metrics["slice_b_unseen_cold_pool"]["unseen_pool_recall_at_100"]
    )
    visual_beats_id_only = vis_unseen_r100 > id_only_unseen_r100

    overall_pass = overall_gain >= float(min_overall_gain)
    cold_pass = (cold_gain >= float(min_cold_gain)) and visual_beats_id_only
    passed = overall_pass or cold_pass

    return {
        "wp3_baseline_overall_cand_recall_at_100": round(float(wp3_baseline_overall_recall), 6),
        "wp3_baseline_cold_start_item_recall_at_100": round(float(wp3_baseline_cold_recall), 6),
        "best_merged_overall_policy": best_overall_policy,
        "best_merged_overall_cand_recall_at_100": round(best_overall_val, 6),
        "delta_overall_cand_recall_at_100": overall_gain,
        "min_overall_gain_threshold": float(min_overall_gain),
        "overall_criterion_met": bool(overall_pass),
        "best_merged_cold_policy": best_cold_policy,
        "best_merged_cold_start_item_recall_at_100": round(best_cold_val, 6),
        "delta_cold_start_item_recall_at_100": cold_gain,
        "min_cold_gain_threshold": float(min_cold_gain),
        "id_meta_visual_unseen_pool_recall_at_100": round(vis_unseen_r100, 6),
        "id_only_unseen_pool_recall_at_100": round(id_only_unseen_r100, 6),
        "visual_signal_beats_id_only": bool(visual_beats_id_only),
        "cold_criterion_met": bool(cold_pass),
        "status": "PASS" if passed else "FAIL",
        "decision_state": "READY_FOR_LEAD_DECISION",
    }


def _load_wp3_ordered_candidates(cf_dir: Path, dev_week: int = 103) -> dict[int, list[str]]:
    part_file = cf_dir / f"target_week={int(dev_week)}" / "part-000.parquet"
    df = pq.read_table(
        part_file,
        columns=[
            "customer_idx",
            "article_id",
            "src_count",
            "src_repurchase_rank",
            "src_cooc_rank",
            "src_als_rank",
            "src_age_pop_rank",
        ],
    ).to_pandas()
    df["neg_src_count"] = -df["src_count"].to_numpy(dtype=np.int16)
    df["min_rank"] = np.minimum.reduce(
        [
            df["src_repurchase_rank"].to_numpy(dtype=np.int32),
            df["src_cooc_rank"].to_numpy(dtype=np.int32),
            df["src_als_rank"].to_numpy(dtype=np.int32),
            df["src_age_pop_rank"].to_numpy(dtype=np.int32),
        ]
    )
    df = df.sort_values(["customer_idx", "neg_src_count", "min_rank"], kind="mergesort")

    ordered: dict[int, list[str]] = defaultdict(list)
    for uid, aid in zip(df["customer_idx"].to_numpy(dtype=np.int32), df["article_id"].astype(str).tolist()):
        ordered[int(uid)].append(aid)
    return dict(ordered)


def _plot_ablation_figure(variants: dict[str, Any], gate_info: dict[str, Any], fig_path: Path) -> None:
    """Plot clean 2-panel Cold-Start & Candidate Pool Ablation chart at 200 DPI."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # Panel A: Slice B Unseen Cold-Start Pool Recall@20 & Recall@100
    labels_a = ["id_only", "id_plus_meta", "id_meta_visual"]
    r20 = [float(variants[m]["slice_b_unseen_cold_pool"]["unseen_pool_recall_at_20"]) * 100.0 for m in labels_a]
    r100 = [float(variants[m]["slice_b_unseen_cold_pool"]["unseen_pool_recall_at_100"]) * 100.0 for m in labels_a]
    rand100 = float(variants["id_meta_visual"]["slice_b_unseen_cold_pool"]["random_baseline_recall_at_100"]) * 100.0

    x_a = np.arange(len(labels_a))
    w_a = 0.34
    bars1 = ax1.bar(x_a - w_a / 2, r20, w_a, label="Recall@20", color="#4C78A8")
    bars2 = ax1.bar(x_a + w_a / 2, r100, w_a, label="Recall@100", color="#F58518")
    ax1.axhline(rand100, linestyle="--", color="#54A24B", linewidth=1.4, label=f"Random@100 ({rand100:.2f}%)")
    ax1.set_title("Panel A: Unseen Cold-Start Pool (Dev Week 103)", fontsize=11, pad=10)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=10)
    ax1.set_ylabel("Recall (%)", fontsize=10)
    ax1.set_ylim(0, max(max(r100), rand100) * 1.25 + 1.0)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)
    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + 0.3, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)

    # Panel B: Slice C Merged 100-Candidate Pool (WP-3 vs WP-3 + Two-Tower id_meta_visual)
    vis_c = variants["id_meta_visual"]["slice_c_merged_100_pool"]
    labels_b = [
        "WP-3 Pool\n(4 sources)",
        "WP-3(85)\n+TT Gen(15)",
        "WP-3(85)\n+TT Unseen(15)",
        "WP-3(80)+Gen(10)\n+Unseen(10)",
    ]
    overall_vals = [
        float(gate_info["wp3_baseline_overall_cand_recall_at_100"]) * 100.0,
        float(vis_c["wp3_85_plus_tt15_general"]["merged_overall_cand_recall_at_100"]) * 100.0,
        float(vis_c["wp3_85_plus_tt15_unseen"]["merged_overall_cand_recall_at_100"]) * 100.0,
        float(vis_c["wp3_80_plus_tt10_gen_tt10_unseen"]["merged_overall_cand_recall_at_100"]) * 100.0,
    ]
    cold_vals = [
        float(gate_info["wp3_baseline_cold_start_item_recall_at_100"]) * 100.0,
        float(vis_c["wp3_85_plus_tt15_general"]["merged_cold_start_item_recall_at_100"]) * 100.0,
        float(vis_c["wp3_85_plus_tt15_unseen"]["merged_cold_start_item_recall_at_100"]) * 100.0,
        float(vis_c["wp3_80_plus_tt10_gen_tt10_unseen"]["merged_cold_start_item_recall_at_100"]) * 100.0,
    ]
    x_b = np.arange(len(labels_b))
    w_b = 0.34
    bars3 = ax2.bar(x_b - w_b / 2, overall_vals, w_b, label="Overall CandRecall@100", color="#4C78A8")
    bars4 = ax2.bar(x_b + w_b / 2, cold_vals, w_b, label="Cold-Start Item Recall@100", color="#E45756")
    ax2.set_title("Panel B: Merged 100-Candidate Pool (Dev Week 103)", fontsize=11, pad=10)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(labels_b, fontsize=9)
    ax2.set_ylabel("Recall@100 (%)", fontsize=10)
    ax2.set_ylim(0, max(max(overall_vals), max(cold_vals)) * 1.25 + 1.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    for b in list(bars3) + list(bars4):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 0.3, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def run_two_tower_ablation_pipeline(
    smoke_test: bool = False,
    epochs_override: int | None = None,
    output_override: str | None = None,
    model_override: str | None = None,
    fig_override: str | None = None,
) -> dict[str, Any]:
    """Run TASK-REC-05: Causal Two-Tower training & 3-variant ablation on Dev Week 103."""
    t_start = time.perf_counter()
    paths = get_paths_config()
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    tt_cfg = dict(model_cfg["recsys"]["two_tower"])
    max_seq_len = int(tt_cfg.get("max_seq_len", 15))
    lookback_weeks = int(tt_cfg.get("history_lookback_weeks", 16))
    train_target_weeks = [int(w) for w in tt_cfg.get("train_target_weeks", list(range(95, 103)))]
    epochs = int(epochs_override if epochs_override is not None else (2 if smoke_test else tt_cfg.get("epochs", 5)))

    io_paths = resolve_two_tower_paths(
        paths,
        smoke_test=smoke_test,
        output_override=output_override,
        model_override=model_override,
        fig_override=fig_override,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TASK-REC-05] Device={device}, mode={'smoke' if smoke_test else 'full'}, epochs={epochs}")

    # 1. Fixed dense catalog vocab & frozen FashionSigLIP visual embeddings
    articles_df = read_delta_active_parquet(
        io_paths["silver_articles"], columns=["article_id", "product_type_no", "colour_group_code"]
    )
    vocab = build_dense_catalog_vocab(articles_df)
    vis_matrix, vis_loaded = _load_visual_embedding_matrix(
        io_paths["visual_embeddings"], vocab["item_to_idx"], vocab["num_items"]
    )
    age_idx_arr = _load_customer_age_idx(io_paths["silver_customers"], vocab["age_to_idx"])
    print(
        f"[TASK-REC-05] Vocab: items={vocab['num_items']}, ptypes={vocab['num_product_types']}, "
        f"colours={vocab['num_colours']}, vis_loaded={vis_loaded}"
    )

    # 2. Dual-layer zero-leakage: scan seen items strictly on weeks <= 102 (NEVER touch week 104!)
    tx_dir = io_paths["silver_transactions"]
    hist_start_week = 103 - lookback_weeks  # week 87
    if smoke_test:
        hist_weeks = [101, 102]
        train_min_w = 102
        max_seen_scan_start = 100
    else:
        hist_weeks = list(range(hist_start_week, 103))  # 87..102
        train_min_w = min(train_target_weeks)  # 95
        max_seen_scan_start = 0

    all_time_seen_articles: set[str] = set()
    hist_frames: list[pd.DataFrame] = []
    max_tx_date: date | None = None

    for w in range(max_seen_scan_start, 103):
        cols = ["customer_idx", "article_id", "t_dat", "week_num"] if w in hist_weeks else ["article_id", "t_dat"]
        part_df = read_delta_active_parquet(tx_dir, partition_filter={"week_num": int(w)}, columns=cols)
        if part_df.empty:
            continue
        all_time_seen_articles.update(part_df["article_id"].astype(str).unique().tolist())
        w_max = pd.to_datetime(part_df["t_dat"]).max().date()
        if max_tx_date is None or w_max > max_tx_date:
            max_tx_date = w_max
        if w in hist_weeks:
            hist_frames.append(part_df)

    assert max_tx_date is not None
    validate_no_temporal_leakage(max_tx_date, target_week_num=103)
    tx_hist_df = pd.concat(hist_frames, ignore_index=True)

    all_catalog_articles = set(vocab["item_to_idx"].keys())
    unseen_all_time_set = all_catalog_articles - all_time_seen_articles
    unseen_item_indices = np.asarray(
        sorted(vocab["item_to_idx"][a] for a in unseen_all_time_set), dtype=np.int32
    )

    trained_16w_articles = set(tx_hist_df["article_id"].astype(str).unique().tolist())
    trained_16w_item_indices = np.asarray(
        sorted(vocab["item_to_idx"][a] for a in trained_16w_articles if a in vocab["item_to_idx"]),
        dtype=np.int32,
    )
    trained_16w_mask = np.zeros(vocab["num_items"] + 1, dtype=bool)
    trained_16w_mask[trained_16w_item_indices] = True

    print(
        f"[TASK-REC-05] Zero-leakage verified (max_date={max_tx_date.isoformat()} < 2020-09-09): "
        f"trained_16w_items={len(trained_16w_item_indices)}, unseen_all_time_items={len(unseen_item_indices)}"
    )

    # 3. Build causal training samples (hist_t_dat < target_t_dat)
    t_samp0 = time.perf_counter()
    samples = build_causal_training_samples(
        tx_df=tx_hist_df,
        item_to_idx=vocab["item_to_idx"],
        user_age_idx_arr=age_idx_arr,
        train_week_min=train_min_w,
        max_seq_len=max_seq_len,
        max_samples=20000 if smoke_test else None,
        seed=seed,
    )
    samp_sec = round(time.perf_counter() - t_samp0, 3)
    print(
        f"[TASK-REC-05] Built {len(samples['target_item'])} causal samples "
        f"(with_hist={int(samples['num_with_history'])}, empty_hist={int(samples['num_empty_history'])}) in {samp_sec}s"
    )

    # 4. Prepare Dev Week 103 Ground Truth & User Histories (NEVER touch Week 104!)
    gt_dev = _load_eval_ground_truth(tx_dir, eval_week=103)
    eval_users = np.asarray(sorted(gt_dev.keys()), dtype=np.int32)
    if smoke_test and len(eval_users) > 1000:
        eval_users = eval_users[:1000]
        gt_dev = {int(u): gt_dev[int(u)] for u in eval_users.tolist()}

    ref_day_int = int((np.datetime64("2020-09-09", "D") - np.datetime64("1970-01-01", "D")).astype(np.int32))
    eval_hist = _build_eval_user_histories(
        eval_users=eval_users,
        tx_hist_df=tx_hist_df,
        item_to_idx=vocab["item_to_idx"],
        user_age_idx_arr=age_idx_arr,
        ref_day_int=ref_day_int,
        max_seq_len=max_seq_len,
    )
    del tx_hist_df, hist_frames
    gc.collect()

    wp3_ordered_by_user = _load_wp3_ordered_candidates(io_paths["candidate_features_dir"], dev_week=103)
    wp3_subset_preds = {u: wp3_ordered_by_user.get(u, [])[:100] for u in eval_users.tolist()}
    wp3_overall_recall = float(candidate_recall_at_k(gt_dev, wp3_subset_preds, k=100))
    wp3_cold_hits = 0
    wp3_cold_pairs = 0
    for u, u_gt in gt_dev.items():
        u_cset = set(wp3_subset_preds[u])
        for aid in u_gt:
            if aid in unseen_all_time_set:
                wp3_cold_pairs += 1
                if aid in u_cset:
                    wp3_cold_hits += 1
    wp3_cold_recall = wp3_cold_hits / float(max(1, wp3_cold_pairs))
    print(
        f"[TASK-REC-05] WP-3 Dev 103 reference ({len(eval_users)} users): "
        f"CandRecall@100={wp3_overall_recall:.6f}, ColdItemRecall@100={wp3_cold_recall:.6f}"
    )

    # 5. Train & evaluate all 3 ablation variants fairly
    variants_report: dict[str, Any] = {}
    best_state_bundle: dict[str, Any] | None = None
    best_selection_score = -1.0

    for mode in ABLATION_MODES:
        print(f"[TASK-REC-05] Training variant '{mode}'...")
        model, train_info = _train_single_variant(
            mode=mode,
            samples=samples,
            vocab=vocab,
            vis_matrix=vis_matrix,
            trained_item_pool_idx=trained_16w_item_indices,
            tt_cfg=tt_cfg,
            seed=seed,
            device=device,
            epochs_override=epochs,
        )
        eval_info = _evaluate_variant_slices(
            mode=mode,
            model=model,
            eval_users=eval_users,
            eval_hist=eval_hist,
            gt_dev=gt_dev,
            vocab=vocab,
            trained_16w_item_mask=trained_16w_mask,
            unseen_all_time_set=unseen_all_time_set,
            unseen_item_indices=unseen_item_indices,
            wp3_ordered_by_user=wp3_ordered_by_user,
            device=device,
        )
        variants_report[mode] = {**train_info, **eval_info}
        print(
            f"  -> {mode}: FullR@100={eval_info['slice_a_full_catalog']['full_catalog_cand_recall_at_100']:.6f}, "
            f"FullMAP@12={eval_info['slice_a_full_catalog']['full_catalog_map_at_12']:.6f}, "
            f"UnseenR@100={eval_info['slice_b_unseen_cold_pool']['unseen_pool_recall_at_100']:.6f}, "
            f"BestMergedColdR@100={max(v['merged_cold_start_item_recall_at_100'] for v in eval_info['slice_c_merged_100_pool'].values()):.6f}, "
            f"VRAM={train_info['peak_vram_mb']}MB ({train_info['train_sec']}s)"
        )

        sel_score = (
            float(eval_info["slice_b_unseen_cold_pool"]["unseen_pool_recall_at_100"])
            if mode == "id_meta_visual"
            else -1.0
        )
        if mode == "id_meta_visual" or best_state_bundle is None or sel_score > best_selection_score:
            best_selection_score = sel_score
            best_state_bundle = {
                "variant_name": mode,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "dev_metrics": variants_report[mode],
            }

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    gate_rec2 = evaluate_gate_rec2(
        id_meta_visual_metrics=variants_report["id_meta_visual"],
        id_only_metrics=variants_report["id_only"],
        wp3_baseline_overall_recall=wp3_overall_recall,
        wp3_baseline_cold_recall=wp3_cold_recall,
    )

    assert best_state_bundle is not None
    ckpt_path = io_paths["model"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "variant_name": best_state_bundle["variant_name"],
            "model_state_dict": best_state_bundle["model_state_dict"],
            "config": {
                "mode": best_state_bundle["variant_name"],
                "num_items": int(vocab["num_items"]),
                "num_product_types": int(vocab["num_product_types"]),
                "num_colours": int(vocab["num_colours"]),
                "num_age_buckets": int(vocab["num_age_buckets"]),
                "embed_dim": int(tt_cfg.get("embed_dim", 64)),
                "num_heads": int(tt_cfg.get("num_heads", 2)),
                "max_seq_len": max_seq_len,
                "decay_lambda": float(tt_cfg.get("decay_lambda_days", 0.03)),
                "temperature": float(tt_cfg.get("temperature", 0.05)),
                "visual_dim": int(vis_matrix.shape[1]),
            },
            "vocab_maps": {
                "item_to_idx": vocab["item_to_idx"],
                "idx_to_article_id": vocab["idx_to_article_id"],
                "ptype_to_idx": vocab["ptype_to_idx"],
                "colour_to_idx": vocab["colour_to_idx"],
                "age_to_idx": vocab["age_to_idx"],
                "item_ptype_arr": vocab["item_ptype_arr"],
                "item_colour_arr": vocab["item_colour_arr"],
            },
            "trained_16w_item_indices": trained_16w_item_indices,
            "unseen_all_time_item_indices": unseen_item_indices,
            "dev_metrics": best_state_bundle["dev_metrics"],
        },
        ckpt_path,
    )

    _plot_ablation_figure(variants_report, gate_rec2, io_paths["figure"])

    report = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "dev_week": 103,
        "final_test_week_locked": 104,
        "max_feature_date_verified": max_tx_date.isoformat(),
        "dataset_stats": {
            "num_catalog_items": int(vocab["num_items"]),
            "num_product_types": int(vocab["num_product_types"]),
            "num_colours": int(vocab["num_colours"]),
            "num_age_buckets": int(vocab["num_age_buckets"]),
            "trained_16w_items": int(len(trained_16w_item_indices)),
            "unseen_all_time_items": int(len(unseen_item_indices)),
            "causal_train_samples": int(len(samples["target_item"])),
            "causal_samples_with_history": int(samples["num_with_history"]),
            "causal_samples_empty_history": int(samples["num_empty_history"]),
            "sample_build_sec": samp_sec,
            "dev_eval_users": int(len(eval_users)),
        },
        "variants": variants_report,
        "selected_checkpoint": {
            "variant_name": best_state_bundle["variant_name"],
            "model_path": ckpt_path.as_posix(),
            "file_size_mb": round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 3),
        },
        "figure_path": io_paths["figure"].as_posix(),
        "gate_rec2": gate_rec2,
    }
    io_paths["report"].parent.mkdir(parents=True, exist_ok=True)
    io_paths["report"].write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TASK-REC-05] Ablation report saved to {io_paths['report']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Two-Tower Retrieval (L4) & Run Cold-Start Ablation.")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--model-out", type=str, default=None)
    parser.add_argument("--fig-out", type=str, default=None)
    args = parser.parse_args()

    run_two_tower_ablation_pipeline(
        smoke_test=args.smoke_test,
        epochs_override=args.epochs,
        output_override=args.output,
        model_override=args.model_out,
        fig_override=args.fig_out,
    )


if __name__ == "__main__":
    main()
