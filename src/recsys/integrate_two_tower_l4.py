"""TASK-REC-06: WP-4 Finale — Export Two-Tower Assets, Update Qdrant, Integrate L4 & Tune Visual Search Beta.

Strictly enforces:
- Branchless `UserTower` ONNX export (`opset<=17`, `ir_version<=11`) passing parity `< 1e-4` on BOTH normal
  and all-empty histories (`0 NaN`, CPU `p95 < 2 ms`).
- Non-destructive Qdrant `update_vectors` for `two_tower_emb` (`64d`, Dot) preserving `visual_emb` (`768d`) & payload,
  with automatic on-demand `docker compose up -d qdrant` / `stop qdrant` lifecycle (or `BLOCKED_DOCKER_OFF` if Docker off).
- Zero Stacking Leakage: trains out-of-time `tt_pre100` (`weeks <= 99`) for train weeks `100..102`, uses
  `models/two_tower_best.pt` (`<= 102`) for Dev `103` & Final Test `104`.
- Protects `gold/candidate_features` (`WP-3`) by writing L4 tables to `gold/candidate_features_l4/`, backs up
  `models/lgbm_ranker.txt` -> `models/lgbm_ranker_l3_backup.txt`, selects between `L4_feature_fusion` (100) and
  `L4_expanded_120` (<=120) on Dev `103`, and evaluates Final Test `104` ONCE on full `silver/transactions` ground truth.
- Tunes `beta` in `[0.0, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30]` for Visual Search Personalization on Dev `103` (2,000 queries), strictly excluding the query self-row (`P0-1`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import gc
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.cv.qdrant_indexer import QdrantCatalogStore
from src.metrics.recsys_metrics import candidate_recall_at_k, map_at_k, recall_at_k
from src.recsys.build_candidate_features import read_delta_active_parquet
from src.recsys.features_gpu import compute_visual_affinity_batch_numpy_or_torch
from src.recsys.lgbm_ranker import FEATURE_COLUMNS, UnifiedLGBMRanker
from src.recsys.train_lgbm_ranker import (
    _compute_shap_and_plot,
    _load_full_ground_truth,
    evaluate_ranked_predictions,
)
from src.recsys.train_two_tower import (
    _build_eval_user_histories,
    _date_series_to_day_int,
    _load_customer_age_idx,
    _load_visual_embedding_matrix,
    _train_single_variant,
    build_causal_training_samples,
    build_dense_catalog_vocab,
)
from src.recsys.two_tower import (
    ItemTower,
    TwoTowerRetrievalModel,
    UserTower,
    export_user_tower_to_onnx,
    verify_user_tower_onnx,
)
from src.utils.config import get_model_config, get_paths_config
from src.utils.id_utils import (
    article_id_to_qdrant_point_id,
    hm_week_num_to_date_range,
    normalize_article_id,
    validate_no_temporal_leakage,
)
from src.utils.seed import seed_everything

BETA_GRID: tuple[float, ...] = (0.0, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30)


def resolve_l4_integration_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
    fig_override: str | None = None,
    cf_l4_override: str | None = None,
    onnx_override: str | None = None,
    item_emb_override: str | None = None,
) -> dict[str, Path]:
    """Resolve production vs isolated smoke-test paths while guarding WP-3 candidate_features."""
    prod_item_emb = Path(
        paths["lakehouse"]["gold"].get(
            "twotower_item_embeddings", "data/lakehouse/gold/twotower_item_embeddings.parquet"
        )
    )
    prod_onnx = Path(paths["models"].get("twotower_user_onnx", "models/two_tower_user.onnx"))
    prod_best_pt = Path("models/two_tower_best.pt")
    prod_pre100_pt = Path("models/two_tower_pre100.pt")
    prod_cf_wp3 = Path(paths["lakehouse"]["gold"]["candidate_features"])
    prod_cf_l4 = Path("data/lakehouse/gold/candidate_features_l4")
    prod_lgbm = Path(paths["models"]["lgbm_ranker"])
    prod_lgbm_backup = Path("models/lgbm_ranker_l3_backup.txt")
    prod_lgbm_l4_alt = Path("models/lgbm_ranker_l4.txt")
    prod_report = Path(paths["reports"]["tables_dir"]) / "recsys_final_comparison.json"
    prod_fig = Path(paths["reports"]["figures_dir"]) / "recsys_progression_l0_to_l4.png"

    base_ro = {
        "silver_articles": Path(paths["lakehouse"]["silver"]["articles"]),
        "silver_customers": Path(paths["lakehouse"]["silver"]["customers"]),
        "silver_transactions": Path(paths["lakehouse"]["silver"]["transactions"]),
        "visual_embeddings": Path(paths["lakehouse"]["gold"]["visual_embeddings"]),
        "als_user_factors": Path(paths["lakehouse"]["gold"]["als_user_factors"]),
        "als_item_factors": Path(paths["lakehouse"]["gold"]["als_item_factors"]),
        "candidate_features_wp3": prod_cf_wp3,
        "baselines_report": Path(paths["reports"]["tables_dir"]) / "recsys_baselines_val.json",
        "als_report": Path(paths["reports"]["tables_dir"]) / "recsys_als_eval.json",
        "lgbm_l3_report": Path(paths["reports"]["tables_dir"]) / "recsys_lgbm_eval.json",
        "two_tower_report": Path(paths["reports"]["tables_dir"]) / "two_tower_ablation.json",
    }

    if not smoke_test:
        out_cf_l4 = Path(cf_l4_override) if cf_l4_override else prod_cf_l4
        if out_cf_l4.resolve() == prod_cf_wp3.resolve():
            raise ValueError(
                f"Safety violation: candidate_features_l4 cannot overwrite WP-3 '{prod_cf_wp3}'."
            )
        return {
            **base_ro,
            "twotower_item_embeddings": Path(item_emb_override) if item_emb_override else prod_item_emb,
            "two_tower_user_onnx": Path(onnx_override) if onnx_override else prod_onnx,
            "two_tower_best_pt": prod_best_pt,
            "two_tower_pre100_pt": prod_pre100_pt,
            "candidate_features_l4": out_cf_l4,
            "lgbm_model_prod": prod_lgbm,
            "lgbm_l3_backup": prod_lgbm_backup,
            "lgbm_l4_alt": prod_lgbm_l4_alt,
            "report": Path(output_override) if output_override else prod_report,
            "figure": Path(fig_override) if fig_override else prod_fig,
            "l4_shap_fig": Path(paths["reports"]["figures_dir"]) / "lgbm_l4_shap_summary.png",
        }

    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_best_pt = smoke_base / "models" / "two_tower_best_smoke.pt"
    resolved_best_input = prod_best_pt if prod_best_pt.exists() else smoke_best_pt

    writable = {
        "twotower_item_embeddings": (
            Path(item_emb_override)
            if item_emb_override
            else (smoke_base / "gold" / "twotower_item_embeddings.parquet")
        ),
        "two_tower_user_onnx": (
            Path(onnx_override)
            if onnx_override
            else (smoke_base / "models" / "two_tower_user_smoke.onnx")
        ),
        "two_tower_pre100_pt": smoke_base / "models" / "two_tower_pre100_smoke.pt",
        "candidate_features_l4": (
            Path(cf_l4_override)
            if cf_l4_override
            else (smoke_base / "gold" / "candidate_features_l4")
        ),
        "lgbm_model_prod": smoke_base / "models" / "lgbm_ranker_smoke.txt",
        "lgbm_l3_backup": smoke_base / "models" / "lgbm_ranker_l3_backup_smoke.txt",
        "lgbm_l4_alt": smoke_base / "models" / "lgbm_ranker_l4_smoke.txt",
        "report": (
            Path(output_override)
            if output_override
            else (smoke_base / "reports" / "recsys_final_comparison_smoke.json")
        ),
        "figure": (
            Path(fig_override)
            if fig_override
            else (smoke_base / "reports" / "recsys_progression_l0_to_l4_smoke.png")
        ),
        "l4_shap_fig": smoke_base / "reports" / "lgbm_l4_shap_summary_smoke.png",
    }

    protected_prod = [
        prod_item_emb,
        prod_onnx,
        prod_best_pt,
        prod_pre100_pt,
        prod_cf_wp3,
        prod_cf_l4,
        prod_lgbm,
        prod_lgbm_backup,
        prod_lgbm_l4_alt,
        prod_report,
        prod_fig,
    ]
    protected_resolved = {p.resolve() for p in protected_prod}
    for key_name, target_p in writable.items():
        if target_p.resolve() in protected_resolved:
            raise ValueError(
                f"Safety violation (A03): smoke path '{key_name}={target_p}' cannot point to production path."
            )

    return {
        **base_ro,
        "two_tower_best_pt": resolved_best_input,
        **writable,
    }


def select_two_tower_checkpoint_for_week(
    target_week: int,
    pre100_ckpt: Path,
    best_ckpt: Path,
    pre100_max_train_week: int = 99,
    best_max_train_week: int = 102,
) -> Path:
    """Enforce zero stacking leakage by routing train weeks 100..102 -> tt_pre100 and 103..104 -> two_tower_best."""
    w = int(target_week)
    if w in (100, 101, 102):
        if int(pre100_max_train_week) >= w:
            raise ValueError(
                f"Stacking leakage detected: pre100_max_train_week={pre100_max_train_week} >= target_week={w}."
            )
        return Path(pre100_ckpt)
    if w in (103, 104):
        if int(best_max_train_week) >= w:
            raise ValueError(
                f"Stacking leakage detected: best_max_train_week={best_max_train_week} >= target_week={w}."
            )
        return Path(best_ckpt)
    raise ValueError(f"Unsupported target_week={w} for Batch 4B L4 stacking (expected 100..104).")


def compute_z_score_safe(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Standardize scores safely, returning zeros if std <= 1e-6 (prevents NaN/Inf on flat candidate scores)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    std = float(np.std(arr))
    if not np.isfinite(std) or std <= 1e-6:
        return np.zeros_like(arr, dtype=np.float64)
    mean = float(np.mean(arr))
    return (arr - mean) / std


def rerank_visual_with_beta(
    article_ids: Sequence[str],
    sim_visual: Sequence[float] | np.ndarray,
    tt_scores: Sequence[float] | np.ndarray,
    beta: float,
) -> list[int]:
    """Return candidate indices sorted by `sim_visual + beta * z_score(tt_scores)` with deterministic tie-break."""
    vis_arr = np.asarray(sim_visual, dtype=np.float64)
    z_tt = compute_z_score_safe(tt_scores)
    blended = vis_arr + float(beta) * z_tt
    order = sorted(
        range(len(article_ids)),
        key=lambda idx: (-float(blended[idx]), -float(vis_arr[idx]), str(article_ids[idx])),
    )
    return order


def select_visual_candidates_excluding_query(
    pool_rows: np.ndarray | Sequence[int],
    sim_scores: torch.Tensor | np.ndarray | Sequence[float],
    q_row: int,
    k_top: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Retrieve Top-K visual candidate rows and cosine similarities strictly excluding `q_row` (P0-1 fix)."""
    pool_arr = np.asarray(pool_rows, dtype=np.int64)
    if pool_arr.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    if isinstance(sim_scores, torch.Tensor):
        sims_t = sim_scores.detach().clone().to(dtype=torch.float32)
        pool_t = torch.from_numpy(pool_arr).to(device=sims_t.device, dtype=torch.long)
        q_self_mask = pool_t == int(q_row)
        sims_t = sims_t.masked_fill(q_self_mask, -2.0)
        eff_k = min(int(k_top), max(1, len(pool_arr) - int(bool(q_self_mask.any().item()))))
        top_vals, top_pos = torch.topk(sims_t, k=eff_k)
        sel_rows = pool_arr[top_pos.cpu().numpy()]
        sel_sims = top_vals.cpu().numpy().astype(np.float64)
    else:
        sims_np = np.asarray(sim_scores, dtype=np.float64).copy()
        q_self_mask = pool_arr == int(q_row)
        sims_np[q_self_mask] = -2.0
        eff_k = min(int(k_top), max(1, len(pool_arr) - int(bool(q_self_mask.any()))))
        top_pos = np.argsort(-sims_np, kind="mergesort")[:eff_k]
        sel_rows = pool_arr[top_pos]
        sel_sims = sims_np[top_pos].astype(np.float64)

    if int(q_row) in sel_rows.tolist():
        raise RuntimeError(f"P0-1 guard failed: query self-row {q_row} leaked into Top-{eff_k}.")
    return sel_rows, sel_sims


def merge_wp3_and_twotower_candidates(
    wp3_rows: list[dict[str, Any]],
    tt_general_top100: Sequence[str],
    tt_unseen_top20: Sequence[str],
    tt_score_lookup: dict[str, float],
    gen_quota: int = 10,
    unseen_quota: int = 10,
) -> list[dict[str, Any]]:
    """Merge WP-3 base rows with Two-Tower ranks/scores + up to 20 deduplicated general/unseen candidates."""
    gen_rank_map = {str(aid): rank for rank, aid in enumerate(tt_general_top100[:100], start=1)}
    unseen_rank_map = {str(aid): 100 + rank for rank, aid in enumerate(tt_unseen_top20[:20], start=1)}

    merged: list[dict[str, Any]] = []
    wp3_set: set[str] = set()
    for row in wp3_rows:
        aid = str(row["article_id"])
        wp3_set.add(aid)
        tt_r = gen_rank_map.get(aid, unseen_rank_map.get(aid, 999))
        upd = dict(row)
        upd["src_twotower_rank"] = int(tt_r)
        upd["src_count"] = int(row.get("src_count", 1)) + (1 if tt_r < 999 else 0)
        upd["tt_score"] = float(tt_score_lookup.get(aid, 0.0))
        upd["is_wp3_base"] = True
        merged.append(upd)

    added_set: set[str] = set()
    extra_items: list[tuple[str, int]] = []
    for aid in tt_general_top100[:100]:
        s_aid = str(aid)
        if len(extra_items) >= gen_quota:
            break
        if s_aid not in wp3_set and s_aid not in added_set:
            added_set.add(s_aid)
            extra_items.append((s_aid, gen_rank_map[s_aid]))

    unseen_added = 0
    for aid in tt_unseen_top20[:20]:
        s_aid = str(aid)
        if unseen_added >= unseen_quota:
            break
        if s_aid not in wp3_set and s_aid not in added_set:
            added_set.add(s_aid)
            extra_items.append((s_aid, unseen_rank_map[s_aid]))
            unseen_added += 1

    for aid, tt_r in extra_items:
        merged.append(
            {
                "article_id": aid,
                "src_repurchase_rank": 999,
                "src_cooc_rank": 999,
                "src_age_pop_rank": 999,
                "src_als_rank": 999,
                "src_twotower_rank": int(tt_r),
                "src_count": 1,
                "tt_score": float(tt_score_lookup.get(aid, 0.0)),
                "is_wp3_base": False,
            }
        )
    return merged


def load_two_tower_checkpoint(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[TwoTowerRetrievalModel, dict[str, Any], dict[str, Any]]:
    """Rebuild `TwoTowerRetrievalModel` + vocab bundle directly from saved checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    vmaps = dict(ckpt["vocab_maps"])

    mode = str(cfg.get("mode", ckpt.get("variant_name", "id_meta_visual")))
    num_items = int(cfg["num_items"])
    visual_dim = int(cfg.get("visual_dim", 768))
    vis_placeholder = (
        torch.zeros((num_items + 1, visual_dim), dtype=torch.float32)
        if mode == "id_meta_visual"
        else None
    )

    item_tower = ItemTower(
        num_items=num_items,
        num_product_types=int(cfg["num_product_types"]),
        num_colours=int(cfg["num_colours"]),
        visual_embeddings=vis_placeholder,
        embed_dim=int(cfg.get("embed_dim", 64)),
        mode=mode,  # type: ignore[arg-type]
    )
    user_tower = UserTower(
        embed_dim=int(cfg.get("embed_dim", 64)),
        num_age_buckets=int(cfg["num_age_buckets"]),
        num_heads=int(cfg.get("num_heads", 2)),
        max_seq_len=int(cfg.get("max_seq_len", 15)),
        decay_lambda=float(cfg.get("decay_lambda", 0.03)),
    )
    model = TwoTowerRetrievalModel(
        item_tower=item_tower,
        user_tower=user_tower,
        temperature=float(cfg.get("temperature", 0.05)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    trained_arr = np.asarray(ckpt["trained_16w_item_indices"], dtype=np.int32)
    trained_mask = np.zeros(num_items + 1, dtype=bool)
    trained_mask[trained_arr] = True

    vocab = {
        "num_items": num_items,
        "num_product_types": int(cfg["num_product_types"]),
        "num_colours": int(cfg["num_colours"]),
        "num_age_buckets": int(cfg["num_age_buckets"]),
        "item_to_idx": vmaps["item_to_idx"],
        "idx_to_article_id": vmaps["idx_to_article_id"],
        "ptype_to_idx": vmaps["ptype_to_idx"],
        "colour_to_idx": vmaps["colour_to_idx"],
        "age_to_idx": vmaps["age_to_idx"],
        "item_ptype_arr": np.asarray(vmaps["item_ptype_arr"], dtype=np.int64),
        "item_colour_arr": np.asarray(vmaps["item_colour_arr"], dtype=np.int64),
        "trained_16w_item_indices": trained_arr,
        "trained_16w_mask": trained_mask,
    }
    return model, vocab, ckpt


def _encode_catalog_vectors(
    model: TwoTowerRetrievalModel,
    vocab: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    num_items = int(vocab["num_items"])
    all_idx = torch.arange(num_items + 1, dtype=torch.long, device=device)
    all_pt = torch.from_numpy(vocab["item_ptype_arr"]).to(device=device, dtype=torch.long)
    all_cl = torch.from_numpy(vocab["item_colour_arr"]).to(device=device, dtype=torch.long)
    if model.item_tower.mode in ("id_plus_meta", "id_meta_visual"):
        cold_np = ~vocab["trained_16w_mask"]
        cold_np[0] = False
        cold_t = torch.from_numpy(cold_np).to(device=device, dtype=torch.bool)
    else:
        cold_t = None
    return model.encode_all_items(
        all_idx, all_pt, all_cl, is_cold_start_mask=cold_t, batch_size=4096
    )


def export_item_embeddings_parquet(
    item_vecs_gpu: torch.Tensor,
    vocab: dict[str, Any],
    out_path: Path,
    model_variant: str = "id_meta_visual",
) -> dict[str, Any]:
    """Save 105,542 x 64d L2-normalized Two-Tower item embeddings to Gold Parquet."""
    num_items = int(vocab["num_items"])
    vecs_np = item_vecs_gpu[1 : num_items + 1].detach().cpu().numpy().astype(np.float32)
    if not bool(np.isfinite(vecs_np).all()):
        raise FloatingPointError("Non-finite values in exported Two-Tower item embeddings.")
    norms = np.linalg.norm(vecs_np, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    if max_norm_err > 1e-4:
        raise ValueError(f"Item embedding L2-norm check failed: max_err={max_norm_err:.6f}")

    article_ids = vocab["idx_to_article_id"][1 : num_items + 1]
    cold_flags = (~vocab["trained_16w_mask"][1 : num_items + 1]).tolist()
    embed_dim = int(vecs_np.shape[1])

    pa_vecs = pa.FixedSizeListArray.from_arrays(pa.array(vecs_np.reshape(-1), type=pa.float32()), embed_dim)
    tbl = pa.table(
        {
            "article_id": pa.array(article_ids, type=pa.string()),
            "two_tower_emb": pa_vecs,
            "is_cold_start_item_w103": pa.array(cold_flags, type=pa.bool_()),
            "model_variant": pa.array([model_variant] * num_items, type=pa.string()),
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, out_path)

    return {
        "path": out_path.as_posix(),
        "num_items": num_items,
        "embed_dim": embed_dim,
        "cold_start_items_count": int(sum(cold_flags)),
        "max_l2_norm_error": round(max_norm_err, 8),
        "nan_or_inf_count": 0,
        "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
    }


def _check_http_ready(url: str, timeout: float = 2.0) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return int(resp.status) == 200
    except Exception:
        return False


def _is_docker_daemon_ready() -> bool:
    try:
        res = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def _run_qdrant_step(
    best_model: TwoTowerRetrievalModel,
    vocab: dict[str, Any],
    item_vecs_gpu: torch.Tensor,
    io_paths: dict[str, Path],
    age_idx_arr: np.ndarray,
    smoke_test: bool,
    skip_qdrant: bool,
    device: torch.device,
) -> dict[str, Any]:
    """Update Qdrant `two_tower_emb` via `update_vectors` (managed on-demand Docker lifecycle)."""
    if skip_qdrant:
        return {"status": "SKIPPED_BY_FLAG", "reason": "--skip-qdrant passed."}

    qdrant_was_up = _check_http_ready("http://localhost:6333/readyz", timeout=2.0)
    started_by_script = False

    if not qdrant_was_up:
        if not _is_docker_daemon_ready():
            return {
                "status": "BLOCKED_DOCKER_OFF",
                "reason": "Qdrant localhost:6333 not reachable and Docker daemon is offline.",
            }
        print("[TASK-REC-06] Starting temporary Qdrant service (`docker compose up -d qdrant`)...")
        up_res = subprocess.run(
            ["docker", "compose", "up", "-d", "qdrant"],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if up_res.returncode != 0:
            return {
                "status": "BLOCKED_DOCKER_OFF",
                "reason": f"docker compose up -d qdrant failed: {up_res.stderr.strip()}",
            }
        started_by_script = True
        deadline = time.perf_counter() + 60.0
        while time.perf_counter() < deadline:
            if _check_http_ready("http://localhost:6333/readyz", timeout=2.0):
                break
            time.sleep(1.0)
        else:
            subprocess.run(["docker", "compose", "stop", "qdrant"], check=False)
            return {
                "status": "BLOCKED_DOCKER_OFF",
                "reason": "Qdrant did not become ready within 60s.",
            }

    collection_name = "hm_products_smoke" if smoke_test else "hm_products"
    store = QdrantCatalogStore(collection_name=collection_name)
    try:
        item_vecs_cpu = item_vecs_gpu.detach().cpu().numpy().astype(np.float32)
        if smoke_test:
            store.ensure_collection(visual_dim=768, two_tower_dim=64, recreate=True)
            vis_tbl = pq.read_table(io_paths["visual_embeddings"], columns=["article_id", "visual_emb"])
            vis_df = vis_tbl.slice(0, 500).to_pandas()
            from qdrant_client.http import models as qmodels

            pts = []
            for aid, v_emb in zip(vis_df["article_id"].astype(str), vis_df["visual_emb"]):
                pts.append(
                    qmodels.PointStruct(
                        id=article_id_to_qdrant_point_id(aid),
                        vector={"visual_emb": [float(x) for x in v_emb]},
                        payload={"article_id": aid, "detector_class": "top"},
                    )
                )
            store.upsert_batch(pts, wait=True)
            aids = vis_df["article_id"].astype(str).tolist()
        else:
            store.ensure_collection(visual_dim=768, two_tower_dim=64, recreate=False)
            vis_tbl = pq.read_table(io_paths["visual_embeddings"], columns=["article_id"])
            aids = vis_tbl["article_id"].to_pylist()

        item_to_idx = vocab["item_to_idx"]
        vecs_to_update = np.asarray(
            [item_vecs_cpu[item_to_idx[str(aid)]] for aid in aids], dtype=np.float32
        )

        t_upd0 = time.perf_counter()
        updated_cnt = store.update_two_tower_vectors(aids, vecs_to_update, batch_size=1000, wait=False)
        info_green = store.wait_for_green(timeout_sec=180.0, poll_interval_sec=1.0)
        upd_sec = round(time.perf_counter() - t_upd0, 3)

        # Integrity check: verify existing visual_emb (768d) & newly added two_tower_emb (64d)
        sample_aid = aids[0] if smoke_test else "0118458003"
        sample_pid = article_id_to_qdrant_point_id(sample_aid)
        retrieved = store.client.retrieve(
            collection_name=collection_name,
            ids=[sample_pid],
            with_vectors=True,
            with_payload=True,
        )
        if not retrieved:
            raise RuntimeError(f"Sample Qdrant point {sample_aid} (id={sample_pid}) missing after update.")
        pt = retrieved[0]
        pt_vecs = pt.vector or {}
        if "visual_emb" not in pt_vecs or "two_tower_emb" not in pt_vecs:
            raise RuntimeError(f"Sample point {sample_aid} missing named vector(s): {list(pt_vecs.keys())}")
        vis_norm = float(np.linalg.norm(np.asarray(pt_vecs["visual_emb"], dtype=np.float32)))
        tt_norm = float(np.linalg.norm(np.asarray(pt_vecs["two_tower_emb"], dtype=np.float32)))
        if len(pt_vecs["visual_emb"]) != 768 or len(pt_vecs["two_tower_emb"]) != 64:
            raise RuntimeError("Named vector dimensions corrupted after update_vectors.")
        if abs(vis_norm - 1.0) > 1e-3 or abs(tt_norm - 1.0) > 1e-3:
            raise RuntimeError(f"Vector norms invalid: vis={vis_norm:.4f}, tt={tt_norm:.4f}")
        if str((pt.payload or {}).get("article_id")) != sample_aid:
            raise RuntimeError("Payload article_id mismatch after update_vectors.")

        # Benchmark 200 real Dev 103 user queries (`two_tower_emb` ANN vs Exact, top_k=50)
        gt_dev = read_delta_active_parquet(
            io_paths["silver_transactions"],
            partition_filter={"week_num": 103},
            columns=["customer_idx"],
        )
        dev_users = np.asarray(sorted(gt_dev["customer_idx"].unique().tolist()), dtype=np.int32)
        n_queries = min(200, len(dev_users))
        q_users = dev_users[:n_queries]
        hist_dfs = [
            read_delta_active_parquet(
                io_paths["silver_transactions"],
                partition_filter={"week_num": wk},
                columns=["customer_idx", "article_id", "t_dat", "week_num"],
            )
            for wk in range(87, 103)
        ]
        tx_hist_df = pd.concat(hist_dfs, ignore_index=True)
        ref_day_int = int(
            (np.datetime64("2020-09-09", "D") - np.datetime64("1970-01-01", "D")).astype(np.int32)
        )
        q_hist = _build_eval_user_histories(
            eval_users=q_users,
            tx_hist_df=tx_hist_df,
            item_to_idx=item_to_idx,
            user_age_idx_arr=age_idx_arr,
            ref_day_int=ref_day_int,
            max_seq_len=15,
        )
        bh = torch.from_numpy(q_hist["hist_items"]).to(device=device, dtype=torch.long)
        bd = torch.from_numpy(q_hist["hist_days"]).to(device=device, dtype=torch.float32)
        ba = torch.from_numpy(q_hist["age_idx"]).to(device=device, dtype=torch.long)
        pt_lut = torch.from_numpy(vocab["item_ptype_arr"]).to(device=device, dtype=torch.long)
        cl_lut = torch.from_numpy(vocab["item_colour_arr"]).to(device=device, dtype=torch.long)
        with torch.no_grad():
            u_vecs = (
                best_model.encode_users(
                    bh, pt_lut[bh], cl_lut[bh], bh == 0, ba, hist_decay_days=bd
                )
                .cpu()
                .numpy()
                .astype(np.float32)
            )
        del tx_hist_df, hist_dfs

        for idx in range(min(20, n_queries)):
            store.search_two_tower(u_vecs[idx], top_k=50, exact=False, use_quantization=True, rescore=True)

        exact_lat: list[float] = []
        ann_lat: list[float] = []
        recalls_at_50: list[float] = []
        for idx in range(n_queries):
            t0 = time.perf_counter()
            ex_res = store.search_two_tower(u_vecs[idx], top_k=50, exact=True)
            exact_lat.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            ann_res = store.search_two_tower(
                u_vecs[idx], top_k=50, exact=False, use_quantization=True, rescore=True, oversampling=2.0
            )
            ann_lat.append((time.perf_counter() - t1) * 1000.0)

            ex_set = {it.article_id for it in ex_res}
            ann_set = {it.article_id for it in ann_res}
            recalls_at_50.append(len(ex_set & ann_set) / float(max(1, len(ex_set))))

        docker_mem = ""
        try:
            st_res = subprocess.run(
                ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", "fashion-qdrant"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            docker_mem = st_res.stdout.strip()
        except Exception:
            pass

        ex_arr = np.asarray(exact_lat, dtype=np.float64)
        ann_arr = np.asarray(ann_lat, dtype=np.float64)
        return {
            "status": "UPDATED_AND_VERIFIED",
            "collection_name": collection_name,
            "collection_status": str(getattr(info_green, "status", "GREEN")),
            "points_count": int(getattr(info_green, "points_count", updated_cnt)),
            "updated_vectors_count": updated_cnt,
            "update_elapsed_sec": upd_sec,
            "integrity_sample": {
                "article_id": sample_aid,
                "visual_emb_dim": len(pt_vecs["visual_emb"]),
                "visual_emb_norm": round(vis_norm, 6),
                "two_tower_emb_dim": len(pt_vecs["two_tower_emb"]),
                "two_tower_emb_norm": round(tt_norm, 6),
            },
            "benchmark_two_tower_top50": {
                "num_queries": n_queries,
                "recall_at_50_vs_exact": round(float(np.mean(recalls_at_50)), 6),
                "exact_p50_ms": round(float(np.percentile(ex_arr, 50)), 3),
                "exact_p95_ms": round(float(np.percentile(ex_arr, 95)), 3),
                "hnsw_int8_rescore_p50_ms": round(float(np.percentile(ann_arr, 50)), 3),
                "hnsw_int8_rescore_p95_ms": round(float(np.percentile(ann_arr, 95)), 3),
            },
            "docker_stats_mem_usage": docker_mem,
            "docker_stopped_after_step": started_by_script,
        }
    finally:
        if started_by_script:
            print("[TASK-REC-06] Stopping temporary Qdrant service (`docker compose stop qdrant`)...")
            subprocess.run(["docker", "compose", "stop", "qdrant"], check=False)


def _train_or_load_pre100(
    io_paths: dict[str, Path],
    vocab: dict[str, Any],
    vis_matrix: np.ndarray,
    age_idx_arr: np.ndarray,
    tt_cfg: dict[str, Any],
    seed: int,
    device: torch.device,
    smoke_test: bool,
) -> tuple[Path, dict[str, Any]]:
    """Train out-of-time `tt_pre100` strictly on `weeks <= 99` (validates no leakage into week 100)."""
    out_ckpt = io_paths["two_tower_pre100_pt"]
    if not smoke_test and out_ckpt.exists():
        ck = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        max_w = int(ck.get("max_train_week", 999))
        if max_w <= 99:
            print(f"[TASK-REC-06] Reusing verified out-of-time checkpoint {out_ckpt} (max_train_week={max_w}).")
            return out_ckpt, ck.get("train_info", {"reused": True, "max_train_week": max_w})

    tx_dir = io_paths["silver_transactions"]
    hist_weeks = [97, 98, 99] if smoke_test else list(range(84, 100))
    train_min_w = 98 if smoke_test else 92
    hist_frames: list[pd.DataFrame] = []
    max_tx_date: date | None = None

    for w in hist_weeks:
        part_df = read_delta_active_parquet(
            tx_dir, partition_filter={"week_num": int(w)}, columns=["customer_idx", "article_id", "t_dat", "week_num"]
        )
        if part_df.empty:
            continue
        w_max = pd.to_datetime(part_df["t_dat"]).max().date()
        if max_tx_date is None or w_max > max_tx_date:
            max_tx_date = w_max
        hist_frames.append(part_df)

    assert max_tx_date is not None
    validate_no_temporal_leakage(max_tx_date, target_week_num=100)
    tx_df = pd.concat(hist_frames, ignore_index=True)

    trained_articles = set(tx_df["article_id"].astype(str).unique().tolist())
    trained_indices = np.asarray(
        sorted(vocab["item_to_idx"][a] for a in trained_articles if a in vocab["item_to_idx"]),
        dtype=np.int32,
    )
    samples = build_causal_training_samples(
        tx_df=tx_df,
        item_to_idx=vocab["item_to_idx"],
        user_age_idx_arr=age_idx_arr,
        train_week_min=train_min_w,
        max_seq_len=int(tt_cfg.get("max_seq_len", 15)),
        max_samples=15000 if smoke_test else None,
        seed=seed,
    )
    del tx_df, hist_frames
    gc.collect()

    print(
        f"[TASK-REC-06] Training out-of-time `tt_pre100` (max_date={max_tx_date.isoformat()} < 2020-08-19, "
        f"samples={len(samples['target_item'])})..."
    )
    model, train_info = _train_single_variant(
        mode="id_meta_visual",
        samples=samples,
        vocab=vocab,
        vis_matrix=vis_matrix,
        trained_item_pool_idx=trained_indices,
        tt_cfg=tt_cfg,
        seed=seed,
        device=device,
        epochs_override=2 if smoke_test else int(tt_cfg.get("epochs", 5)),
    )
    train_info["max_train_week"] = 99
    train_info["max_tx_date_verified"] = max_tx_date.isoformat()

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "variant_name": "id_meta_visual",
            "max_train_week": 99,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": {
                "mode": "id_meta_visual",
                "num_items": int(vocab["num_items"]),
                "num_product_types": int(vocab["num_product_types"]),
                "num_colours": int(vocab["num_colours"]),
                "num_age_buckets": int(vocab["num_age_buckets"]),
                "embed_dim": int(tt_cfg.get("embed_dim", 64)),
                "num_heads": int(tt_cfg.get("num_heads", 2)),
                "max_seq_len": int(tt_cfg.get("max_seq_len", 15)),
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
            "trained_16w_item_indices": trained_indices,
            "train_info": train_info,
        },
        out_ckpt,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return out_ckpt, train_info


def _scan_first_seen_weeks(tx_dir: Path, max_week: int = 103, min_week: int = 0) -> dict[str, int]:
    """Scan silver/transactions once up to `max_week` to map each `article_id` -> earliest `week_num`."""
    first_seen: dict[str, int] = {}
    for w in range(min_week, max_week + 1):
        df = read_delta_active_parquet(tx_dir, partition_filter={"week_num": int(w)}, columns=["article_id"])
        if df.empty:
            continue
        for aid in df["article_id"].astype(str).unique().tolist():
            if aid not in first_seen:
                first_seen[aid] = int(w)
    return first_seen


def _build_l4_candidate_features_week(
    w: int,
    ckpt_path: Path,
    io_paths: dict[str, Path],
    articles_meta: dict[str, np.ndarray],
    vis_matrix: np.ndarray,
    has_vis_mask: np.ndarray,
    age_idx_arr: np.ndarray,
    user_age_arr: np.ndarray,
    first_seen_week: dict[str, int],
    device: torch.device,
    smoke_test: bool,
) -> dict[str, Any]:
    """Populate `tt_score` & `src_twotower_rank` on WP-3 rows + append up to 20 TT general/unseen rows."""
    t_w0 = time.perf_counter()
    model, vocab, ckpt = load_two_tower_checkpoint(ckpt_path, device=device)
    max_ck_w = int(ckpt.get("max_train_week", 102))
    if max_ck_w >= w:
        raise ValueError(f"Stacking leakage in week {w}: checkpoint max_train_week={max_ck_w}.")

    item_to_idx = vocab["item_to_idx"]
    idx_to_aid = vocab["idx_to_article_id"]
    num_items = int(vocab["num_items"])
    item_vecs_gpu = _encode_catalog_vectors(model, vocab, device=device)

    wp3_path = io_paths["candidate_features_wp3"] / f"target_week={int(w)}" / "part-000.parquet"
    wp3_df = pd.read_parquet(wp3_path)
    if smoke_test:
        keep_u = wp3_df["customer_idx"].unique()[:200]
        wp3_df = wp3_df[wp3_df["customer_idx"].isin(keep_u)].copy()
    wp3_df = wp3_df.sort_values(["target_week", "customer_idx", "article_id"], kind="mergesort").reset_index(
        drop=True
    )

    active_users = wp3_df["customer_idx"].unique().astype(np.int32)
    active_user_set = set(active_users.tolist())
    u_to_row = {int(u): r for r, u in enumerate(active_users.tolist())}
    n_active = len(active_users)

    # Read 16-week lookback strictly before week `w`
    w_start, _ = hm_week_num_to_date_range(w)
    cutoff_ord = (w_start - timedelta(days=1)).toordinal()
    hist_weeks = list(range(max(0, w - 16), w))
    hist_frames = [
        read_delta_active_parquet(
            io_paths["silver_transactions"],
            partition_filter={"week_num": int(wk)},
            columns=["t_dat", "customer_idx", "article_id", "price", "sales_channel_id", "week_num"],
        )
        for wk in hist_weeks
    ]
    hist_df = pd.concat([f for f in hist_frames if not f.empty], ignore_index=True)
    hist_dates = pd.to_datetime(hist_df["t_dat"]).dt.date
    max_dt: date = hist_dates.max()
    validate_no_temporal_leakage(max_dt, w)

    hist_df["article_id"] = hist_df["article_id"].astype(str)
    hist_df["t_dat_ord"] = hist_dates.map(lambda d: d.toordinal()).to_numpy(dtype=np.int32)

    global_med_price = float(hist_df["price"].median())
    item_price_map = hist_df.groupby("article_id", sort=False)["price"].mean().to_dict()
    s1w_map = hist_df[hist_df["week_num"] == (w - 1)].groupby("article_id", sort=False).size().to_dict()
    s4w_map = hist_df[hist_df["week_num"] >= (w - 4)].groupby("article_id", sort=False).size().to_dict()

    hist_active = hist_df[hist_df["customer_idx"].isin(active_user_set)].copy()
    del hist_df, hist_frames
    gc.collect()

    # Build user vectors from strictly pre-w histories
    ref_day_int = int(
        (np.datetime64(w_start.isoformat(), "D") - np.datetime64("1970-01-01", "D")).astype(np.int32)
    )
    eval_hist = _build_eval_user_histories(
        eval_users=active_users,
        tx_hist_df=hist_active,
        item_to_idx=item_to_idx,
        user_age_idx_arr=age_idx_arr,
        ref_day_int=ref_day_int,
        max_seq_len=15,
    )
    pt_lut = torch.from_numpy(vocab["item_ptype_arr"]).to(device=device, dtype=torch.long)
    cl_lut = torch.from_numpy(vocab["item_colour_arr"]).to(device=device, dtype=torch.long)

    u_vecs_gpu = torch.zeros((n_active, item_vecs_gpu.shape[1]), dtype=torch.float32, device=device)
    hist_it_t = torch.from_numpy(eval_hist["hist_items"]).long()
    hist_d_t = torch.from_numpy(eval_hist["hist_days"]).float()
    age_t = torch.from_numpy(eval_hist["age_idx"]).long()
    with torch.no_grad():
        for s in range(0, n_active, 1024):
            e = min(s + 1024, n_active)
            bh = hist_it_t[s:e].to(device)
            bd = hist_d_t[s:e].to(device)
            ba = age_t[s:e].to(device)
            u_vecs_gpu[s:e] = model.encode_users(
                bh, pt_lut[bh], cl_lut[bh], bh == 0, ba, hist_decay_days=bd
            ).float()

    # Unseen catalog before week w (0 tx in weeks < w)
    unseen_idx_list = [
        idx
        for idx in range(1, num_items + 1)
        if first_seen_week.get(idx_to_aid[idx], 9999) >= w
    ]
    unseen_idx_np = np.asarray(unseen_idx_list, dtype=np.int32)
    unseen_t = torch.from_numpy(unseen_idx_np).to(device=device, dtype=torch.long)

    full_t = item_vecs_gpu[1:].T
    unseen_mat_t = item_vecs_gpu[unseen_t].T if len(unseen_idx_np) > 0 else None

    top100_gen = np.zeros((n_active, min(100, num_items)), dtype=np.int32)
    top20_unseen = np.zeros((n_active, min(20, max(1, len(unseen_idx_np)))), dtype=np.int32)
    with torch.no_grad():
        for s in range(0, n_active, 1024):
            e = min(s + 1024, n_active)
            uv = u_vecs_gpu[s:e]
            _, g_idx = torch.topk(uv @ full_t, k=top100_gen.shape[1], dim=1)
            top100_gen[s:e] = (g_idx + 1).cpu().numpy().astype(np.int32)
            if unseen_mat_t is not None and len(unseen_idx_np) > 0:
                k_u = min(20, len(unseen_idx_np))
                _, u_pos = torch.topk(uv @ unseen_mat_t, k=k_u, dim=1)
                top20_unseen[s:e, :k_u] = unseen_t[u_pos].cpu().numpy().astype(np.int32)

    # 1. Exact tt_score on WP-3 base rows
    wp3_u_rows = np.asarray([u_to_row[int(u)] for u in wp3_df["customer_idx"].to_numpy(dtype=np.int32)], dtype=np.int32)
    wp3_i_idx = np.asarray([item_to_idx[a] for a in wp3_df["article_id"].astype(str).tolist()], dtype=np.int32)

    n_wp3 = len(wp3_df)
    wp3_tt_scores = np.zeros(n_wp3, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_wp3, 524_288):
            e = min(s + 524_288, n_wp3)
            ur = torch.from_numpy(wp3_u_rows[s:e]).to(device=device, dtype=torch.long)
            ii = torch.from_numpy(wp3_i_idx[s:e]).to(device=device, dtype=torch.long)
            wp3_tt_scores[s:e] = (u_vecs_gpu[ur] * item_vecs_gpu[ii]).sum(dim=1).cpu().numpy().astype(np.float32)

    # 2. Populate `src_twotower_rank`, update `src_count`, and pick up to 20 extra TT candidates per user
    wp3_tt_ranks = np.full(n_wp3, 999, dtype=np.int16)
    wp3_uids = wp3_df["customer_idx"].to_numpy(dtype=np.int32)
    split_idx = np.flatnonzero(np.diff(wp3_uids)) + 1
    starts = np.concatenate(([0], split_idx))
    ends = np.concatenate((split_idx, [n_wp3]))

    extra_u_ids: list[int] = []
    extra_u_rows: list[int] = []
    extra_i_idx: list[int] = []
    extra_tt_ranks: list[int] = []

    for s, e in zip(starts, ends):
        uid = int(wp3_uids[s])
        r = u_to_row[uid]
        gen_row = top100_gen[r].tolist()
        unseen_row = top20_unseen[r].tolist() if len(unseen_idx_np) > 0 else []
        gen_rmap = {it: rk for rk, it in enumerate(gen_row, start=1)}
        uns_rmap = {it: 100 + rk for rk, it in enumerate(unseen_row, start=1) if it > 0}

        wp3_set: set[int] = set()
        for pos in range(s, e):
            it = int(wp3_i_idx[pos])
            wp3_set.add(it)
            wp3_tt_ranks[pos] = gen_rmap.get(it, uns_rmap.get(it, 999))

        added: set[int] = set()
        g_cnt = 0
        for it in gen_row:
            if g_cnt >= 10:
                break
            if it not in wp3_set and it not in added:
                added.add(it)
                extra_u_ids.append(uid)
                extra_u_rows.append(r)
                extra_i_idx.append(it)
                extra_tt_ranks.append(gen_rmap[it])
                g_cnt += 1

        u_cnt = 0
        for it in unseen_row:
            if u_cnt >= 10:
                break
            if it > 0 and it not in wp3_set and it not in added:
                added.add(it)
                extra_u_ids.append(uid)
                extra_u_rows.append(r)
                extra_i_idx.append(it)
                extra_tt_ranks.append(uns_rmap[it])
                u_cnt += 1

    wp3_df["tt_score"] = wp3_tt_scores
    wp3_df["src_twotower_rank"] = wp3_tt_ranks
    wp3_df["src_count"] = (wp3_df["src_count"].to_numpy(dtype=np.int8) + (wp3_tt_ranks < 999).astype(np.int8)).astype(
        np.int8
    )
    wp3_df["is_wp3_base"] = np.ones(n_wp3, dtype=bool)

    # 3. Compute all 24 FEATURE_COLUMNS + exact ground truth label for the extra rows
    n_ext = len(extra_i_idx)
    ext_u_ids_np = np.asarray(extra_u_ids, dtype=np.int32)
    ext_u_rows_np = np.asarray(extra_u_rows, dtype=np.int32)
    ext_i_idx_np = np.asarray(extra_i_idx, dtype=np.int32)
    ext_aids = [idx_to_aid[idx] for idx in extra_i_idx]

    gt_w = _load_full_ground_truth(io_paths["silver_transactions"], w, allowed_users=active_user_set)
    gt_sets = {u: set(items) for u, items in gt_w.items()}
    ext_labels = np.asarray([1 if aid in gt_sets.get(int(u), ()) else 0 for u, aid in zip(extra_u_ids, ext_aids)], dtype=np.int8)

    ext_tt_scores = np.zeros(n_ext, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_ext, 524_288):
            e = min(s + 524_288, n_ext)
            ur = torch.from_numpy(ext_u_rows_np[s:e]).to(device=device, dtype=torch.long)
            ii = torch.from_numpy(ext_i_idx_np[s:e]).to(device=device, dtype=torch.long)
            ext_tt_scores[s:e] = (u_vecs_gpu[ur] * item_vecs_gpu[ii]).sum(dim=1).cpu().numpy().astype(np.float32)

    del item_vecs_gpu, u_vecs_gpu, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Exact ALS dot product for extra pairs
    als_u_df = read_delta_active_parquet(
        io_paths["als_user_factors"], partition_filter={"target_week": int(w)}, columns=["customer_idx", "features"]
    )
    als_u_act = als_u_df[als_u_df["customer_idx"].isin(active_user_set)].reset_index(drop=True)
    als_i_df = read_delta_active_parquet(
        io_paths["als_item_factors"], partition_filter={"target_week": int(w)}, columns=["article_id", "features"]
    )
    als_rank = len(als_i_df["features"].iloc[0]) if not als_i_df.empty else 64
    u_als_dense = np.zeros((n_active, als_rank), dtype=np.float32)
    i_als_dense = np.zeros((num_items + 1, als_rank), dtype=np.float32)
    if not als_u_act.empty and not als_i_df.empty:
        u_mat = np.asarray(als_u_act["features"].tolist(), dtype=np.float32)
        for ri, uid in enumerate(als_u_act["customer_idx"].to_numpy(dtype=np.int32)):
            u_als_dense[u_to_row[int(uid)]] = u_mat[ri]
        i_mat = np.asarray(als_i_df["features"].tolist(), dtype=np.float32)
        for ri, aid in enumerate(als_i_df["article_id"].astype(str).tolist()):
            di = item_to_idx.get(aid, 0)
            if di > 0:
                i_als_dense[di] = i_mat[ri]
    ext_als_scores = np.sum(u_als_dense[ext_u_rows_np] * i_als_dense[ext_i_idx_np], axis=1).astype(np.float32)
    del als_u_df, als_u_act, als_i_df, u_als_dense, i_als_dense

    # Visual affinity on GPU from recent-5 visual history
    hist_active["item_dense"] = hist_active["article_id"].map(item_to_idx).fillna(0).astype(np.int32)
    hist_active["ptype_no"] = articles_meta["product_type_no"][hist_active["item_dense"].to_numpy()]
    hist_active["colour_code"] = articles_meta["colour_group_code"][hist_active["item_dense"].to_numpy()]

    user_recent_idx = np.zeros((n_active, 5), dtype=np.int32)
    user_recent_mask = np.zeros((n_active, 5), dtype=np.float32)
    hist_vis = hist_active[has_vis_mask[hist_active["item_dense"].to_numpy()]].sort_values(
        ["customer_idx", "t_dat_ord", "article_id"], ascending=[True, False, True], kind="mergesort"
    )
    for uid, grp in hist_vis.groupby("customer_idx", sort=False):
        r_idx = u_to_row[int(uid)]
        items_5 = grp["item_dense"].head(5).to_numpy(dtype=np.int32)
        k_len = len(items_5)
        user_recent_idx[r_idx, :k_len] = items_5
        user_recent_mask[r_idx, :k_len] = 1.0

    ext_vis_scores = compute_visual_affinity_batch_numpy_or_torch(
        item_embeddings=vis_matrix,
        user_recent_item_indices=user_recent_idx,
        user_recent_mask=user_recent_mask,
        candidate_user_rows=ext_u_rows_np,
        candidate_item_indices=ext_i_idx_np,
        batch_size=262_144,
        device=device.type,
    )

    # User x Item & Item & User stats matching build_candidate_features.py
    user_avg_price = hist_active.groupby("customer_idx", sort=False)["price"].mean().to_dict()
    user_tx_16w = hist_active.groupby("customer_idx", sort=False).size().to_dict()
    user_tx_4w = (
        hist_active[hist_active["week_num"] >= (w - 4)].groupby("customer_idx", sort=False).size().to_dict()
    )
    user_online_cnt = (
        hist_active[hist_active["sales_channel_id"] == 2].groupby("customer_idx", sort=False).size().to_dict()
    )
    ui_grp = hist_active.groupby(["customer_idx", "item_dense"], sort=False).agg(
        cnt=("t_dat_ord", "size"), last_ord=("t_dat_ord", "max")
    )
    ui_cnt_map: dict[tuple[int, int], int] = {}
    ui_days_map: dict[tuple[int, int], int] = {}
    for (uid, a_idx), row in zip(ui_grp.index, ui_grp.itertuples(index=False)):
        key = (int(uid), int(a_idx))
        ui_cnt_map[key] = int(row.cnt)
        ui_days_map[key] = min(999, max(0, cutoff_ord - int(row.last_ord)))
    upt_counts = hist_active.groupby(["customer_idx", "ptype_no"], sort=False).size().to_dict()
    ucol_counts = hist_active.groupby(["customer_idx", "colour_code"], sort=False).size().to_dict()
    del hist_active, hist_vis, ui_grp
    gc.collect()

    item_s1w_lut = np.zeros(num_items + 1, dtype=np.int32)
    item_s4w_lut = np.zeros(num_items + 1, dtype=np.int32)
    item_price_lut = np.full(num_items + 1, global_med_price, dtype=np.float32)
    for aid, cnt in s1w_map.items():
        d = item_to_idx.get(aid, 0)
        if d > 0:
            item_s1w_lut[d] = int(cnt)
    for aid, cnt in s4w_map.items():
        d = item_to_idx.get(aid, 0)
        if d > 0:
            item_s4w_lut[d] = int(cnt)
    for aid, pr in item_price_map.items():
        d = item_to_idx.get(aid, 0)
        if d > 0:
            item_price_lut[d] = float(pr)

    ext_pt = articles_meta["product_type_no"][ext_i_idx_np]
    ext_col = articles_meta["colour_group_code"][ext_i_idx_np]
    ext_idx_g = articles_meta["index_group_no"][ext_i_idx_np]
    ext_garm = articles_meta["garment_group_no"][ext_i_idx_np]
    ext_s1w = item_s1w_lut[ext_i_idx_np]
    ext_s4w = item_s4w_lut[ext_i_idx_np]
    ext_trend = (ext_s1w.astype(np.float32) / (ext_s4w.astype(np.float32) / 4.0 + 1.0)).astype(np.float32)

    u_tx4w_lut = np.asarray([int(user_tx_4w.get(int(u), 0)) for u in active_users], dtype=np.int16)
    u_tx16w_lut = np.asarray([int(user_tx_16w.get(int(u), 0)) for u in active_users], dtype=np.int32)
    u_online_lut = np.asarray(
        [
            (float(user_online_cnt.get(int(u), 0)) / float(user_tx_16w[int(u)]))
            if int(u) in user_tx_16w
            else 0.704
            for u in active_users
        ],
        dtype=np.float32,
    )
    u_avg_p_lut = np.asarray([float(user_avg_price.get(int(u), np.nan)) for u in active_users], dtype=np.float32)
    ext_u_avg_p = u_avg_p_lut[ext_u_rows_np]
    ext_price_diff = np.where(
        np.isnan(ext_u_avg_p), 0.0, item_price_lut[ext_i_idx_np] - ext_u_avg_p
    ).astype(np.float32)

    ext_ui_cnt = np.asarray(
        [ui_cnt_map.get((int(u), int(a)), 0) for u, a in zip(extra_u_ids, extra_i_idx)], dtype=np.int16
    )
    ext_ui_days = np.asarray(
        [ui_days_map.get((int(u), int(a)), 999) for u, a in zip(extra_u_ids, extra_i_idx)], dtype=np.int16
    )
    ext_tot16 = np.maximum(1, u_tx16w_lut[ext_u_rows_np]).astype(np.float32)
    ext_ptype_aff = (
        np.asarray(
            [upt_counts.get((int(u), int(p)), 0) for u, p in zip(extra_u_ids, ext_pt.tolist())],
            dtype=np.float32,
        )
        / ext_tot16
    ).astype(np.float32)
    ext_col_aff = (
        np.asarray(
            [ucol_counts.get((int(u), int(c)), 0) for u, c in zip(extra_u_ids, ext_col.tolist())],
            dtype=np.float32,
        )
        / ext_tot16
    ).astype(np.float32)

    extra_df = pd.DataFrame(
        {
            "target_week": np.full(n_ext, int(w), dtype=np.int16),
            "customer_idx": ext_u_ids_np,
            "article_id": ext_aids,
            "label": ext_labels,
            "src_repurchase_rank": np.full(n_ext, 999, dtype=np.int16),
            "src_cooc_rank": np.full(n_ext, 999, dtype=np.int16),
            "src_age_pop_rank": np.full(n_ext, 999, dtype=np.int16),
            "src_als_rank": np.full(n_ext, 999, dtype=np.int16),
            "src_twotower_rank": np.asarray(extra_tt_ranks, dtype=np.int16),
            "src_count": np.ones(n_ext, dtype=np.int8),
            "als_score": ext_als_scores,
            "tt_score": ext_tt_scores,
            "visual_affinity_score": ext_vis_scores,
            "user_item_purchase_cnt": ext_ui_cnt,
            "days_since_last_buy_item": ext_ui_days,
            "user_ptype_affinity": ext_ptype_aff,
            "user_colour_affinity": ext_col_aff,
            "price_diff_user_avg": ext_price_diff,
            "item_sales_1w": ext_s1w,
            "item_sales_4w": ext_s4w,
            "item_trend_ratio": ext_trend,
            "user_age": user_age_arr[ext_u_ids_np],
            "user_total_tx_4w": u_tx4w_lut[ext_u_rows_np],
            "user_online_ratio": u_online_lut[ext_u_rows_np],
            "product_type_no": ext_pt,
            "colour_group_code": ext_col,
            "index_group_no": ext_idx_g,
            "garment_group_no": ext_garm,
            "is_wp3_base": np.zeros(n_ext, dtype=bool),
        }
    )

    combined = pd.concat([wp3_df, extra_df], ignore_index=True)
    del wp3_df, extra_df
    combined = combined.sort_values(["target_week", "customer_idx", "article_id"], kind="mergesort").reset_index(
        drop=True
    )

    dup_cnt = int(combined.duplicated(subset=["target_week", "customer_idx", "article_id"]).sum())
    if dup_cnt != 0:
        raise ValueError(f"Duplicate keys detected in gold/candidate_features_l4 week {w}: {dup_cnt}")

    num_cols = ["target_week", "customer_idx", "label"] + list(FEATURE_COLUMNS)
    nan_inf = sum(int((~np.isfinite(combined[c].to_numpy(dtype=np.float64))).sum()) for c in num_cols)
    if nan_inf != 0:
        raise ValueError(f"Non-finite features detected in week {w}: {nan_inf}")

    out_dir = io_paths["candidate_features_l4"] / f"target_week={int(w)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "part-000.parquet"
    combined.to_parquet(out_file, index=False)

    # Recall diagnostics for this week's pool
    unseen_w_set = {aid for aid in idx_to_aid[1:] if first_seen_week.get(aid, 9999) >= w}
    cold_pairs = sum(sum(1 for aid in items if aid in unseen_w_set) for items in gt_w.values())

    cands_120: dict[int, list[str]] = defaultdict(list)
    for uid, aid in zip(combined["customer_idx"].to_numpy(dtype=np.int32), combined["article_id"].astype(str)):
        cands_120[int(uid)].append(aid)
    cold_hits = sum(
        sum(1 for aid in gt_w[u] if aid in unseen_w_set and aid in set(cands_120.get(u, ())))
        for u in gt_w
    )
    summary = {
        "target_week": int(w),
        "checkpoint_used": ckpt_path.as_posix(),
        "max_feature_date_verified": max_dt.isoformat(),
        "active_users": n_active,
        "wp3_base_rows": n_wp3,
        "extra_twotower_rows": n_ext,
        "total_rows": len(combined),
        "avg_candidates_per_user": round(len(combined) / float(max(1, n_active)), 3),
        "cand_recall_l4_pool": round(float(candidate_recall_at_k(gt_w, cands_120, k=120)), 6),
        "cold_start_pairs": cold_pairs,
        "cold_start_pool_recall": round(cold_hits / float(max(1, cold_pairs)), 6),
        "parquet_size_mb": round(out_file.stat().st_size / (1024.0 * 1024.0), 3),
        "elapsed_sec": round(time.perf_counter() - t_w0, 3),
    }
    del combined
    gc.collect()
    return summary


def _evaluate_with_cold_items(
    eval_df: pd.DataFrame,
    scores: np.ndarray,
    gt: dict[int, list[str]],
    unseen_items_set: set[str],
    cand_k: int,
) -> dict[str, Any]:
    """Compute full metrics (MAP@12, Recall@12, CandRecall@K) plus Cold-Start Item Recall@12 and @K."""
    base = evaluate_ranked_predictions(eval_df, scores, gt, k=12, cand_k=cand_k)
    rank_frame = pd.DataFrame(
        {
            "customer_idx": eval_df["customer_idx"].to_numpy(dtype=np.int32),
            "article_id": eval_df["article_id"].astype(str).to_numpy(),
            "neg_score": -np.asarray(scores, dtype=np.float64),
        }
    ).sort_values(["customer_idx", "neg_score", "article_id"], kind="mergesort")

    uids = rank_frame["customer_idx"].to_numpy(dtype=np.int32)
    aids = rank_frame["article_id"].to_numpy()
    split_idx = np.flatnonzero(np.diff(uids)) + 1
    starts = np.concatenate(([0], split_idx))
    ends = np.concatenate((split_idx, [len(uids)]))

    cold_total = 0
    cold_hits_12 = 0
    cold_hits_k = 0
    for s, e in zip(starts, ends):
        u = int(uids[s])
        u_gt_cold = [a for a in gt.get(u, ()) if a in unseen_items_set]
        if not u_gt_cold:
            continue
        u_list = aids[s:e].tolist()
        top12_set = set(u_list[:12])
        topk_set = set(u_list[:cand_k])
        for a in u_gt_cold:
            cold_total += 1
            if a in top12_set:
                cold_hits_12 += 1
            if a in topk_set:
                cold_hits_k += 1

    base["cand_k"] = int(cand_k)
    base["cold_start_item_pairs"] = cold_total
    base["cold_start_item_recall_at_12"] = round(cold_hits_12 / float(max(1, cold_total)), 6)
    base["cold_start_item_recall_at_pool"] = round(cold_hits_k / float(max(1, cold_total)), 6)
    return base


def _load_l4_train_df(
    cf_l4_dir: Path,
    train_weeks: Sequence[int],
    wp3_base_only: bool,
    limit_users_per_week: int | None = None,
) -> pd.DataFrame:
    cols = ["target_week", "customer_idx", "label", "is_wp3_base"] + list(FEATURE_COLUMNS)
    frames: list[pd.DataFrame] = []
    for w in train_weeks:
        pq_path = cf_l4_dir / f"target_week={int(w)}" / "part-000.parquet"
        df_w = pd.read_parquet(pq_path, columns=cols)
        if wp3_base_only:
            df_w = df_w[df_w["is_wp3_base"]].copy()
        if limit_users_per_week is not None:
            keep_u = df_w["customer_idx"].unique()[: int(limit_users_per_week)]
            df_w = df_w[df_w["customer_idx"].isin(keep_u)].copy()
        df_w.drop(columns=["is_wp3_base"], inplace=True)
        frames.append(df_w)
    combined = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()
    return combined


def _load_l4_eval_df(cf_l4_dir: Path, week_num: int, wp3_base_only: bool = False) -> pd.DataFrame:
    cols = ["target_week", "customer_idx", "article_id", "label", "is_wp3_base"] + list(FEATURE_COLUMNS)
    df_w = pd.read_parquet(cf_l4_dir / f"target_week={int(week_num)}" / "part-000.parquet", columns=cols)
    if wp3_base_only:
        df_w = df_w[df_w["is_wp3_base"]].copy()
    return df_w.sort_values(["target_week", "customer_idx", "article_id"], kind="mergesort").reset_index(
        drop=True
    )


def tune_visual_search_beta(
    best_model: TwoTowerRetrievalModel,
    vocab: dict[str, Any],
    item_vecs_gpu: torch.Tensor,
    io_paths: dict[str, Path],
    age_idx_arr: np.ndarray,
    device: torch.device,
    seed: int = 42,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Sweep `beta` on 2,000 Dev 103 visual-search queries (`score = sim_visual + beta * z_score(tt_score)`)."""
    t0 = time.perf_counter()
    art_df = read_delta_active_parquet(
        io_paths["silver_articles"],
        columns=["article_id", "detector_class", "product_type_no", "colour_group_code"],
    )
    art_df["article_id"] = [normalize_article_id(x) for x in art_df["article_id"].tolist()]
    art_det = dict(zip(art_df["article_id"], art_df["detector_class"].astype(str)))
    art_pt = dict(zip(art_df["article_id"], art_df["product_type_no"].to_numpy(dtype=np.int32).tolist()))
    art_col = dict(zip(art_df["article_id"], art_df["colour_group_code"].to_numpy(dtype=np.int32).tolist()))

    vis_tbl = pq.read_table(io_paths["visual_embeddings"], columns=["article_id", "visual_emb"]).to_pandas()
    vis_aids = [normalize_article_id(x) for x in vis_tbl["article_id"].astype(str).tolist()]
    vis_vecs_np = np.stack(vis_tbl["visual_emb"].to_numpy()).astype(np.float32)
    vis_aid_to_row = {aid: i for i, aid in enumerate(vis_aids)}
    vis_det_arr = np.asarray([art_det.get(aid, "other") for aid in vis_aids])

    # Load Dev 103 purchases + 16w user histories (weeks 87..102)
    dev_tx = read_delta_active_parquet(
        io_paths["silver_transactions"],
        partition_filter={"week_num": 103},
        columns=["customer_idx", "article_id"],
    )
    dev_tx["article_id"] = dev_tx["article_id"].astype(str)
    dev_tx = dev_tx[dev_tx["article_id"].isin(vis_aid_to_row)].copy()

    hist_frames = [
        read_delta_active_parquet(
            io_paths["silver_transactions"],
            partition_filter={"week_num": int(wk)},
            columns=["customer_idx", "article_id", "t_dat", "week_num"],
        )
        for wk in (range(101, 103) if smoke_test else range(87, 103))
    ]
    hist_df = pd.concat([f for f in hist_frames if not f.empty], ignore_index=True)
    warm_users_set = set(hist_df["customer_idx"].unique().tolist())
    dev_tx = dev_tx[dev_tx["customer_idx"].isin(warm_users_set)].drop_duplicates(
        subset=["customer_idx", "article_id"]
    )

    n_target = 200 if smoke_test else 2000
    sampled = dev_tx.sample(n=min(n_target, len(dev_tx)), random_state=seed).reset_index(drop=True)
    q_users = sampled["customer_idx"].to_numpy(dtype=np.int32)
    target_aids = sampled["article_id"].tolist()

    ref_day_int = int((np.datetime64("2020-09-09", "D") - np.datetime64("1970-01-01", "D")).astype(np.int32))
    q_hist = _build_eval_user_histories(
        eval_users=q_users,
        tx_hist_df=hist_df,
        item_to_idx=vocab["item_to_idx"],
        user_age_idx_arr=age_idx_arr,
        ref_day_int=ref_day_int,
        max_seq_len=15,
    )
    del hist_df, hist_frames, dev_tx
    gc.collect()

    pt_lut = torch.from_numpy(vocab["item_ptype_arr"]).to(device=device, dtype=torch.long)
    cl_lut = torch.from_numpy(vocab["item_colour_arr"]).to(device=device, dtype=torch.long)
    with torch.no_grad():
        bh = torch.from_numpy(q_hist["hist_items"]).to(device=device, dtype=torch.long)
        bd = torch.from_numpy(q_hist["hist_days"]).to(device=device, dtype=torch.float32)
        ba = torch.from_numpy(q_hist["age_idx"]).to(device=device, dtype=torch.long)
        u_vecs = best_model.encode_users(
            bh, pt_lut[bh], cl_lut[bh], bh == 0, ba, hist_decay_days=bd
        ).float()

    # Build top-50 same-detector_class visual retrieval candidates from simulated query q != target_item
    vis_gpu = torch.from_numpy(vis_vecs_np).to(device=device, dtype=torch.float32)
    vis_gpu_t = vis_gpu.T
    item_vecs_cpu = item_vecs_gpu.detach().cpu().numpy().astype(np.float32)
    u_vecs_cpu = u_vecs.detach().cpu().numpy().astype(np.float32)
    item_to_idx = vocab["item_to_idx"]
    vis_tt_mat = np.asarray(
        [item_vecs_cpu[item_to_idx[aid]] for aid in vis_aids], dtype=np.float32
    )  # (105099, 64)

    det_row_groups: dict[str, np.ndarray] = {}
    for det_cls in np.unique(vis_det_arr).tolist():
        det_row_groups[str(det_cls)] = np.flatnonzero(vis_det_arr == det_cls)

    cand_vis_rows: list[np.ndarray] = []
    cand_sim_vis: list[np.ndarray] = []
    cand_tt_raw: list[np.ndarray] = []
    target_vis_rows: list[int] = []
    valid_query_idx: list[int] = []

    with torch.no_grad():
        for qi, t_aid in enumerate(target_aids):
            t_row = vis_aid_to_row[t_aid]
            det_cls = str(art_det.get(t_aid, "other"))
            pool_rows = det_row_groups.get(det_cls, np.arange(len(vis_aids)))
            if len(pool_rows) < 15:
                pool_rows = np.arange(len(vis_aids))
            pool_t = torch.from_numpy(pool_rows).to(device=device, dtype=torch.long)

            # Closest non-identical item as simulated user photo query q != target_item
            sim_to_t = vis_gpu[t_row] @ vis_gpu[pool_t].T
            self_mask = pool_t == t_row
            sim_to_t = sim_to_t.masked_fill(self_mask, -2.0)
            q_pos = int(torch.argmax(sim_to_t).item())
            q_row = int(pool_rows[q_pos])

            # Retrieve Top-50 items of same detector_class closest to q (STRICTLY excluding q_row itself — Fix P0-1)
            q_sims = vis_gpu[q_row] @ vis_gpu[pool_t].T
            sel_rows, sel_sims = select_visual_candidates_excluding_query(
                pool_rows=pool_rows,
                sim_scores=q_sims,
                q_row=q_row,
                k_top=50,
            )

            tt_raw = (vis_tt_mat[sel_rows] @ u_vecs_cpu[qi]).astype(np.float64)
            cand_vis_rows.append(sel_rows)
            cand_sim_vis.append(sel_sims)
            cand_tt_raw.append(tt_raw)
            target_vis_rows.append(t_row)
            valid_query_idx.append(qi)

    del vis_gpu, vis_gpu_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    beta_results: list[dict[str, Any]] = []
    for beta in BETA_GRID:
        hits_12 = 0
        rr_12 = 0.0
        cos_sum = 0.0
        tc_sum = 0.0
        for q_local, t_row in enumerate(target_vis_rows):
            sel_rows = cand_vis_rows[q_local]
            sel_sims = cand_sim_vis[q_local]
            tt_raw = cand_tt_raw[q_local]
            sel_aids = [vis_aids[r] for r in sel_rows]
            t_aid = vis_aids[t_row]
            t_pt = art_pt.get(t_aid, -999)
            t_col = art_col.get(t_aid, -999)

            order = rerank_visual_with_beta(sel_aids, sel_sims, tt_raw, beta=beta)[:12]
            top12_rows = [sel_rows[idx] for idx in order]
            top12_sims = [sel_sims[idx] for idx in order]
            cos_sum += float(np.mean(top12_sims))

            tc_matches = sum(
                1
                for r in top12_rows
                if art_pt.get(vis_aids[r], -1) == t_pt and art_col.get(vis_aids[r], -1) == t_col
            )
            tc_sum += tc_matches / float(max(1, len(top12_rows)))

            if t_row in top12_rows:
                hits_12 += 1
                rank_1 = top12_rows.index(t_row) + 1
                rr_12 += 1.0 / float(rank_1)

        n_q = float(max(1, len(valid_query_idx)))
        beta_results.append(
            {
                "beta": float(beta),
                "hit_rate_at_12": round(hits_12 / n_q, 6),
                "mrr_at_12": round(rr_12 / n_q, 6),
                "mean_visual_cosine_at_12": round(cos_sum / n_q, 6),
                "type_colour_consistency_at_12": round(tc_sum / n_q, 6),
            }
        )

    baseline_row = beta_results[0]
    baseline_hit = float(baseline_row["hit_rate_at_12"])
    baseline_mrr = float(baseline_row["mrr_at_12"])
    baseline_cos = float(baseline_row["mean_visual_cosine_at_12"])
    baseline_tc = float(baseline_row["type_colour_consistency_at_12"])

    # Strict guardrails: do not sacrifice HitRate@12, Visual Cosine@12, or Type+Colour@12 > 1.0 pp
    eligible = [
        r
        for r in beta_results
        if r["hit_rate_at_12"] >= baseline_hit - 0.01
        and r["mean_visual_cosine_at_12"] >= baseline_cos - 0.01
        and r["type_colour_consistency_at_12"] >= baseline_tc - 0.01
    ]
    best_beta_row = max(
        eligible or [baseline_row],
        key=lambda r: (r["mrr_at_12"], r["hit_rate_at_12"], -r["beta"]),
    )
    sel_mrr = float(best_beta_row["mrr_at_12"])
    return {
        "num_queries": len(valid_query_idx),
        "query_self_excluded": True,
        "baseline_hit_rate_at_12": baseline_hit,
        "baseline_mrr_at_12": baseline_mrr,
        "baseline_visual_cosine_at_12": baseline_cos,
        "baseline_type_colour_at_12": baseline_tc,
        "visual_cosine_floor": round(baseline_cos - 0.01, 6),
        "selection_constraints": {"max_hit_drop": 0.01, "max_cos_drop": 0.01, "max_tc_drop": 0.01},
        "selected_beta": float(best_beta_row["beta"]),
        "selected_metrics": best_beta_row,
        "mrr_delta_vs_zero": round(sel_mrr - baseline_mrr, 6),
        "mrr_rel_delta_pct": round(((sel_mrr - baseline_mrr) / max(1e-9, baseline_mrr)) * 100.0, 2),
        "sweep_results": beta_results,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _update_yaml_beta_if_changed(config_path: Path, new_beta: float) -> bool:
    raw = config_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    cur = float(parsed["recsys"]["visual_search_personalization_beta"])
    if abs(cur - float(new_beta)) < 1e-9:
        return False
    lines = raw.splitlines()
    updated = False
    for idx, line in enumerate(lines):
        if line.strip().startswith("visual_search_personalization_beta:"):
            lines[idx] = f"  visual_search_personalization_beta: {float(new_beta):.2f}"
            updated = True
            break
    if updated:
        config_path.write_text("\n".join(lines) + ("\n" if raw.endswith("\n") else ""), encoding="utf-8")
    return updated


def _plot_final_progression(
    progression_rows: list[dict[str, Any]],
    beta_info: dict[str, Any],
    fig_path: Path,
) -> None:
    """Plot 2-panel DPI 200 publication figure: Panel A (L0->L4 MAP@12) & Panel B (Beta Sweep)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=200)

    labels = [r["short_label"] for r in progression_rows]
    dev_vals = [float(r["dev_map_at_12"]) for r in progression_rows]
    test_vals = [float(r["test_map_at_12"]) if r.get("test_map_at_12") is not None else np.nan for r in progression_rows]

    x = np.arange(len(labels)) * 1.15
    w = 0.42
    b1 = ax1.bar(x - w / 2, dev_vals, w, label="Dev Week 103", color="#4C78A8")
    b2 = ax1.bar(x + w / 2, [0.0 if np.isnan(v) else v for v in test_vals], w, label="Final Test Week 104", color="#F58518")
    for idx, val in enumerate(test_vals):
        if np.isnan(val):
            b2[idx].set_alpha(0.0)
    ax1.set_title("Panel A: RecSys Progression L0 -> L4 (MAP@12)", fontsize=11.5, pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8, rotation=16, ha="right")
    ax1.set_ylabel("MAP@12", fontsize=10)
    max_y = max(max(dev_vals), max([v for v in test_vals if not np.isnan(v)] or [0.0]))
    ax1.set_ylim(0, max_y * 1.30 + 0.002)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True)
    for bar, v in zip(b1, dev_vals):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.0005,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            rotation=90,
        )
    for bar, v in zip(b2, test_vals):
        if not np.isnan(v):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.0005,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                rotation=90,
            )

    # Panel B: Beta Sweep (MRR@12 vs Visual Cosine@12)
    sweep = beta_info["sweep_results"]
    betas = [float(r["beta"]) for r in sweep]
    mrrs = [float(r["mrr_at_12"]) for r in sweep]
    cosines = [float(r["mean_visual_cosine_at_12"]) for r in sweep]
    sel_beta = float(beta_info["selected_beta"])

    ax2.plot(betas, mrrs, marker="o", linewidth=2.2, color="#E45756", label="Target Hit MRR@12 (left)")
    ax2.axvline(sel_beta, linestyle="--", color="#54A24B", linewidth=1.4, label=f"Selected β* = {sel_beta:.2f}")
    ax2.set_title("Panel B: Visual Search Personalization β-Sweep (Dev 103)", fontsize=11.5, pad=10)
    ax2.set_xlabel("Personalization Weight β", fontsize=10)
    ax2.set_ylabel("Target Hit MRR@12", fontsize=10, color="#E45756")
    ax2.tick_params(axis="y", labelcolor="#E45756")
    ax2.set_ylim(min(mrrs) - 0.015, max(mrrs) + 0.025)
    ax2.grid(True, linestyle=":", alpha=0.5)

    ax2_r = ax2.twinx()
    ax2_r.plot(betas, cosines, marker="s", linestyle="-.", linewidth=1.8, color="#4C78A8", label="Mean Visual Cosine@12 (right)")
    ax2_r.set_ylabel("Mean Visual Cosine@12", fontsize=10, color="#4C78A8")
    ax2_r.tick_params(axis="y", labelcolor="#4C78A8")
    cos_min, cos_max = min(cosines), max(cosines)
    ax2_r.set_ylim(cos_min - 0.012, cos_max + 0.018)

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right", fontsize=8.3, frameon=True)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)


def run_l4_integration_pipeline(
    smoke_test: bool = False,
    n_jobs: int = 6,
    skip_qdrant: bool = False,
    output_override: str | None = None,
    fig_override: str | None = None,
) -> dict[str, Any]:
    """Execute complete TASK-REC-06 pipeline: Assets -> Qdrant -> Out-of-time L4 -> Beta -> Report."""
    t_start = time.perf_counter()
    paths = get_paths_config()
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    tt_cfg = dict(model_cfg["recsys"]["two_tower"])
    io_paths = resolve_l4_integration_paths(
        paths=paths,
        smoke_test=smoke_test,
        output_override=output_override,
        fig_override=fig_override,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TASK-REC-06] Device={device}, mode={'smoke' if smoke_test else 'full'}, n_jobs={n_jobs}")

    # Shared Silver metadata & frozen visual matrix
    articles_df = read_delta_active_parquet(
        io_paths["silver_articles"],
        columns=["article_id", "product_type_no", "colour_group_code", "index_group_no", "garment_group_no"],
    ).sort_values("article_id", kind="mergesort").reset_index(drop=True)
    articles_df["article_id"] = [normalize_article_id(x) for x in articles_df["article_id"].tolist()]
    articles_meta = {
        "product_type_no": np.concatenate([np.zeros(1, dtype=np.int32), articles_df["product_type_no"].to_numpy(dtype=np.int32)]),
        "colour_group_code": np.concatenate([np.zeros(1, dtype=np.int32), articles_df["colour_group_code"].to_numpy(dtype=np.int32)]),
        "index_group_no": np.concatenate([np.zeros(1, dtype=np.int32), articles_df["index_group_no"].to_numpy(dtype=np.int32)]),
        "garment_group_no": np.concatenate([np.zeros(1, dtype=np.int32), articles_df["garment_group_no"].to_numpy(dtype=np.int32)]),
    }

    # Step A: Load models/two_tower_best.pt -> export item Parquet + UserTower ONNX
    if not io_paths["two_tower_best_pt"].exists():
        raise FileNotFoundError(
            f"Required Batch 4A checkpoint '{io_paths['two_tower_best_pt']}' not found."
        )
    best_model, vocab, _ = load_two_tower_checkpoint(io_paths["two_tower_best_pt"], device=device)
    vis_matrix, _ = _load_visual_embedding_matrix(
        io_paths["visual_embeddings"], vocab["item_to_idx"], vocab["num_items"]
    )
    has_vis_mask = (np.linalg.norm(vis_matrix, axis=1) > 0.0)
    age_idx_arr = _load_customer_age_idx(io_paths["silver_customers"], vocab["age_to_idx"])

    cust_df = read_delta_active_parquet(io_paths["silver_customers"], columns=["customer_idx", "age"])
    user_age_arr = np.full(int(cust_df["customer_idx"].max()) + 1, 32, dtype=np.int16)
    user_age_arr[cust_df["customer_idx"].to_numpy(dtype=np.int32)] = cust_df["age"].to_numpy(dtype=np.int16)
    del cust_df

    item_vecs_best_gpu = _encode_catalog_vectors(best_model, vocab, device=device)
    item_emb_report = export_item_embeddings_parquet(
        item_vecs_best_gpu, vocab, io_paths["twotower_item_embeddings"], model_variant="id_meta_visual"
    )
    print(f"[TASK-REC-06] Exported Two-Tower item embeddings: {item_emb_report}")

    onnx_path = export_user_tower_to_onnx(
        best_model.user_tower,
        io_paths["two_tower_user_onnx"],
        max_seq_len=int(tt_cfg.get("max_seq_len", 15)),
        embed_dim=int(tt_cfg.get("embed_dim", 64)),
        opset_version=17,
    )
    onnx_report = verify_user_tower_onnx(
        best_model.user_tower,
        onnx_path,
        max_seq_len=int(tt_cfg.get("max_seq_len", 15)),
        embed_dim=int(tt_cfg.get("embed_dim", 64)),
        num_runs=200,
        seed=seed,
    )
    print(f"[TASK-REC-06] Verified UserTower ONNX: {onnx_report}")
    if not onnx_report["parity_passed"]:
        raise RuntimeError(f"UserTower ONNX parity failed: {onnx_report}")
    from scripts.export_onnx_sidecars import export_twotower_user_sidecar

    export_twotower_user_sidecar(
        pt_path=io_paths["two_tower_best_pt"],
        onnx_path=onnx_path,
        meta_path=onnx_path.with_suffix(".meta.json"),
    )

    # Step B: Qdrant non-destructive `update_vectors` & benchmark
    qdrant_report = _run_qdrant_step(
        best_model=best_model,
        vocab=vocab,
        item_vecs_gpu=item_vecs_best_gpu,
        io_paths=io_paths,
        age_idx_arr=age_idx_arr,
        smoke_test=smoke_test,
        skip_qdrant=skip_qdrant,
        device=device,
    )
    print(f"[TASK-REC-06] Qdrant step status: {qdrant_report.get('status')}")

    # Step D (run before freeing best_model / item_vecs_best_gpu): Tune Visual Search Beta on Dev 103
    beta_report = tune_visual_search_beta(
        best_model=best_model,
        vocab=vocab,
        item_vecs_gpu=item_vecs_best_gpu,
        io_paths=io_paths,
        age_idx_arr=age_idx_arr,
        device=device,
        seed=seed,
        smoke_test=smoke_test,
    )
    print(
        f"[TASK-REC-06] Beta tuning complete: selected_beta={beta_report['selected_beta']}, "
        f"MRR@12={beta_report['selected_metrics']['mrr_at_12']:.6f}"
    )

    del best_model, item_vecs_best_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    # Step C1: Out-of-time `tt_pre100` (`weeks <= 99`)
    pre100_ckpt, pre100_info = _train_or_load_pre100(
        io_paths=io_paths,
        vocab=vocab,
        vis_matrix=vis_matrix,
        age_idx_arr=age_idx_arr,
        tt_cfg=tt_cfg,
        seed=seed,
        device=device,
        smoke_test=smoke_test,
    )

    # Step C2: Build `gold/candidate_features_l4/` strictly without stacking leakage
    first_seen_week = _scan_first_seen_weeks(
        io_paths["silver_transactions"],
        max_week=103,
        min_week=95 if smoke_test else 0,
    )
    l4_weeks = [102, 103] if smoke_test else [100, 101, 102, 103, 104]
    l4_pool_summary: dict[str, Any] = {}
    for w in l4_weeks:
        routed_ckpt = select_two_tower_checkpoint_for_week(
            target_week=w,
            pre100_ckpt=pre100_ckpt,
            best_ckpt=io_paths["two_tower_best_pt"],
            pre100_max_train_week=99,
            best_max_train_week=102,
        )
        print(f"[TASK-REC-06] Building candidate_features_l4 for week={w} using {routed_ckpt.name}...")
        w_sum = _build_l4_candidate_features_week(
            w=w,
            ckpt_path=routed_ckpt,
            io_paths=io_paths,
            articles_meta=articles_meta,
            vis_matrix=vis_matrix,
            has_vis_mask=has_vis_mask,
            age_idx_arr=age_idx_arr,
            user_age_arr=user_age_arr,
            first_seen_week=first_seen_week,
            device=device,
            smoke_test=smoke_test,
        )
        l4_pool_summary[str(w)] = w_sum
        print(
            f"  -> week {w}: rows={w_sum['total_rows']}, pool_recall={w_sum['cand_recall_l4_pool']:.6f}, "
            f"cold_pool_recall={w_sum['cold_start_pool_recall']:.6f} ({w_sum['elapsed_sec']}s)"
        )

    del vis_matrix, has_vis_mask, age_idx_arr, user_age_arr
    gc.collect()

    # Step C3: Train & compare `L4_feature_fusion` (100) vs `L4_expanded_120` (<=120) on Dev 103
    train_weeks = [102] if smoke_test else [100, 101, 102]
    dev_week = 103
    test_week = 103 if smoke_test else 104

    unseen_w103 = {aid for aid in vocab["idx_to_article_id"][1:] if first_seen_week.get(aid, 9999) >= 103}
    unseen_w104 = {aid for aid in vocab["idx_to_article_id"][1:] if first_seen_week.get(aid, 9999) >= 104}

    dev_full_df = _load_l4_eval_df(io_paths["candidate_features_l4"], dev_week, wp3_base_only=False)
    dev_base_df = dev_full_df[dev_full_df["is_wp3_base"]].reset_index(drop=True)
    dev_allowed = set(dev_full_df["customer_idx"].unique().tolist()) if smoke_test else None
    gt_dev = _load_full_ground_truth(io_paths["silver_transactions"], dev_week, allowed_users=dev_allowed)

    # Backup existing L3 model before evaluating/saving L4
    prod_lgbm_orig = Path(paths["models"]["lgbm_ranker"])
    if not smoke_test and prod_lgbm_orig.exists() and not io_paths["lgbm_l3_backup"].exists():
        shutil.copy2(prod_lgbm_orig, io_paths["lgbm_l3_backup"])
        print(f"[TASK-REC-06] Backed up L3 LightGBM model to {io_paths['lgbm_l3_backup']}")

    # Evaluate L3 cold-start baseline directly on WP-3 base rows (100 cands) if backup/prod exists
    l3_model_file = io_paths["lgbm_l3_backup"] if io_paths["lgbm_l3_backup"].exists() else prod_lgbm_orig
    l3_dev_eval: dict[str, Any] | None = None
    l3_test_eval: dict[str, Any] | None = None
    if l3_model_file.exists():
        l3_ranker = UnifiedLGBMRanker(model_path=l3_model_file)
        l3_ranker.load()
        l3_dev_scores = l3_ranker.predict_scores(dev_base_df, feature_cols=FEATURE_COLUMNS)
        l3_dev_eval = _evaluate_with_cold_items(dev_base_df, l3_dev_scores, gt_dev, unseen_w103, cand_k=100)
        del l3_dev_scores

    l4_params = {
        "objective": "binary",
        "metric": "auc",
        "num_leaves": 63,
        "learning_rate": 0.05,
        "n_estimators": 800,
        "early_stopping_rounds": 50,
        "colsample_bytree": 0.8,
        "subsample": 0.8,
        "subsample_freq": 1,
        "min_child_samples": 100,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": int(n_jobs),
    }

    l4_dev_results: dict[str, Any] = {}
    l4_rankers: dict[str, tuple[UnifiedLGBMRanker, bool, int]] = {}

    for v_name, base_only, eval_df_v, cand_k in (
        ("L4_feature_fusion", True, dev_base_df, 100),
        ("L4_expanded_120", False, dev_full_df, 120),
    ):
        print(f"[TASK-REC-06] Training '{v_name}' (n_jobs={n_jobs})...")
        t_v0 = time.perf_counter()
        tr_df = _load_l4_train_df(io_paths["candidate_features_l4"], train_weeks, wp3_base_only=base_only)
        ranker = UnifiedLGBMRanker()
        ranker.train(
            tr_df,
            eval_df_v,
            feature_cols=FEATURE_COLUMNS,
            drop_all_zero_train_groups=False,
            params_override=l4_params,
            already_sorted=True,
            val_drop_all_zero_for_early_stopping=False,
        )
        n_tr = len(tr_df)
        del tr_df
        gc.collect()

        scores_dev = ranker.predict_scores(eval_df_v, feature_cols=FEATURE_COLUMNS)
        m_dev = _evaluate_with_cold_items(eval_df_v, scores_dev, gt_dev, unseen_w103, cand_k=cand_k)
        l4_dev_results[v_name] = {
            "train_rows": n_tr,
            "best_iteration": ranker.best_iteration,
            "train_eval_sec": round(time.perf_counter() - t_v0, 3),
            **m_dev,
        }
        l4_rankers[v_name] = (ranker, base_only, cand_k)
        print(
            f"  -> {v_name}: Dev MAP@12={m_dev['map_at_12']:.6f}, Recall@12={m_dev['recall_at_12']:.6f}, "
            f"ColdR@12={m_dev['cold_start_item_recall_at_12']:.6f}, "
            f"ColdR@{cand_k}={m_dev['cold_start_item_recall_at_pool']:.6f}, best_iter={ranker.best_iteration}"
        )

    best_l4_name = max(
        l4_dev_results.keys(),
        key=lambda k: (l4_dev_results[k]["map_at_12"], l4_dev_results[k]["recall_at_12"]),
    )
    best_l4_ranker, best_base_only, best_cand_k = l4_rankers[best_l4_name]
    for k in list(l4_rankers.keys()):
        if k != best_l4_name:
            del l4_rankers[k]
    gc.collect()

    # Model protection rule (Section 0.3): update models/lgbm_ranker.txt ONLY if L4 strictly beats L3 on Dev 103
    l3_ref_dev_map12 = float(l3_dev_eval["map_at_12"]) if l3_dev_eval else 0.0
    l4_beats_l3_dev = float(l4_dev_results[best_l4_name]["map_at_12"]) > l3_ref_dev_map12
    if l4_beats_l3_dev:
        saved_l4_model_path = io_paths["lgbm_model_prod"]
        best_l4_ranker.booster.save_model(str(saved_l4_model_path))
        io_paths["lgbm_l4_alt"].parent.mkdir(parents=True, exist_ok=True)
        best_l4_ranker.booster.save_model(str(io_paths["lgbm_l4_alt"]))
    else:
        saved_l4_model_path = io_paths["lgbm_l4_alt"]
        saved_l4_model_path.parent.mkdir(parents=True, exist_ok=True)
        best_l4_ranker.booster.save_model(str(saved_l4_model_path))

    # TreeSHAP on winning L4 (20,000 Dev 103 rows)
    shap_eval_df = dev_base_df if best_base_only else dev_full_df
    shap_l4 = _compute_shap_and_plot(
        ranker=best_l4_ranker,
        dev_df=shap_eval_df,
        feature_cols=FEATURE_COLUMNS,
        sample_size=2000 if smoke_test else 20000,
        seed=seed,
        shap_fig_path=io_paths["l4_shap_fig"],
        model_label=best_l4_name,
    )
    shap_lookup = {r["feature"]: r for r in shap_l4["feature_importance_24"]}

    del dev_full_df, dev_base_df
    gc.collect()

    # Final Test Holdout Week 104 (evaluated ONCE on full silver/transactions ground truth)
    print(f"[TASK-REC-06] Evaluating '{best_l4_name}' ONCE on Final Test Week {test_week}...")
    test_full_df = _load_l4_eval_df(io_paths["candidate_features_l4"], test_week, wp3_base_only=False)
    test_base_df = test_full_df[test_full_df["is_wp3_base"]].reset_index(drop=True)
    test_allowed = set(test_full_df["customer_idx"].unique().tolist()) if smoke_test else None
    gt_test = _load_full_ground_truth(io_paths["silver_transactions"], test_week, allowed_users=test_allowed)
    unseen_test = unseen_w103 if smoke_test else unseen_w104

    if l3_model_file.exists():
        l3_ranker = UnifiedLGBMRanker(model_path=l3_model_file)
        l3_ranker.load()
        l3_test_scores = l3_ranker.predict_scores(test_base_df, feature_cols=FEATURE_COLUMNS)
        l3_test_eval = _evaluate_with_cold_items(test_base_df, l3_test_scores, gt_test, unseen_test, cand_k=100)
        del l3_test_scores

    test_target_df = test_base_df if best_base_only else test_full_df
    l4_test_scores = best_l4_ranker.predict_scores(test_target_df, feature_cols=FEATURE_COLUMNS)
    l4_test_eval = _evaluate_with_cold_items(test_target_df, l4_test_scores, gt_test, unseen_test, cand_k=best_cand_k)

    # Also evaluate non-winning L4 variant? Brief says pick 1 L4 on Dev 103 -> evaluate 1x on Final Test 104!
    # We strictly lock Test 104 to the winning L4 variant only.
    del test_full_df, test_base_df
    gc.collect()

    # Step E: Aggregate complete L0 -> L4 comparison table
    base_rep = json.loads(io_paths["baselines_report"].read_text(encoding="utf-8"))
    als_rep = json.loads(io_paths["als_report"].read_text(encoding="utf-8"))
    lgbm_rep = json.loads(io_paths["lgbm_l3_report"].read_text(encoding="utf-8"))
    tt_rep = json.loads(io_paths["two_tower_report"].read_text(encoding="utf-8"))

    b103 = base_rep["weeks"]["103"]["baselines"]
    b104 = base_rep["weeks"]["104"]["baselines"]
    a103 = als_rep["evaluation"]["103"]["L2_als_with_age_pop_fallback"]
    a104 = als_rep["evaluation"]["104"]["L2_als_with_age_pop_fallback"]
    l3_nv_103 = lgbm_rep["rq1_visual_ablation"]["dev"]["without_visual"]
    l3_nv_104 = lgbm_rep["rq1_visual_ablation"]["test"]["without_visual"]
    l3_v_103 = lgbm_rep["dev_model_selection"]["L3_binary_logloss"]
    l3_v_104 = lgbm_rep["final_test_holdout"]["L3_binary_logloss"]

    def _extract_cand_recall(row: dict[str, Any] | None) -> Any:
        if not row:
            return None
        return row.get(
            "candidate_recall_at_pool",
            row.get("candidate_recall_at_120", row.get("candidate_recall_at_100")),
        )

    progression = [
        {
            "stage": "L0_age_pop",
            "short_label": "L0 AgePop",
            "candidate_pool_k": 100,
            "dev_map_at_12": b103["L0_age_pop"]["map_at_12"],
            "test_map_at_12": b104["L0_age_pop"]["map_at_12"],
            "dev_recall_at_12": b103["L0_age_pop"]["recall_at_12"],
            "test_recall_at_12": b104["L0_age_pop"]["recall_at_12"],
            "dev_cand_recall": b103["L0_age_pop"]["candidate_recall_at_100"],
            "test_cand_recall": b104["L0_age_pop"]["candidate_recall_at_100"],
            "dev_cold_item_recall_pool": None,
            "test_cold_item_recall_pool": None,
        },
        {
            "stage": "L1_hybrid_heuristic",
            "short_label": "L1 Hybrid",
            "candidate_pool_k": 100,
            "dev_map_at_12": b103["L1_hybrid_heuristic"]["map_at_12"],
            "test_map_at_12": b104["L1_hybrid_heuristic"]["map_at_12"],
            "dev_recall_at_12": b103["L1_hybrid_heuristic"]["recall_at_12"],
            "test_recall_at_12": b104["L1_hybrid_heuristic"]["recall_at_12"],
            "dev_cand_recall": b103["L1_hybrid_heuristic"]["candidate_recall_at_100"],
            "test_cand_recall": b104["L1_hybrid_heuristic"]["candidate_recall_at_100"],
            "dev_cold_item_recall_pool": None,
            "test_cold_item_recall_pool": None,
        },
        {
            "stage": "L2_als_with_age_pop_fallback",
            "short_label": "L2 ALS+Pop",
            "candidate_pool_k": 100,
            "dev_map_at_12": a103["map_at_12"],
            "test_map_at_12": a104["map_at_12"],
            "dev_recall_at_12": a103["recall_at_12"],
            "test_recall_at_12": a104["recall_at_12"],
            "dev_cand_recall": a103["candidate_recall_at_100"],
            "test_cand_recall": a104["candidate_recall_at_100"],
            "dev_cold_item_recall_pool": None,
            "test_cold_item_recall_pool": None,
        },
        {
            "stage": "L3_without_visual",
            "short_label": "L3 NoVis",
            "candidate_pool_k": 100,
            "dev_map_at_12": l3_nv_103["map_at_12"],
            "test_map_at_12": l3_nv_104["map_at_12"],
            "dev_recall_at_12": l3_nv_103["recall_at_12"],
            "test_recall_at_12": l3_nv_104["recall_at_12"],
            "dev_cand_recall": l3_nv_103["candidate_recall_at_100"],
            "test_cand_recall": l3_nv_104["candidate_recall_at_100"],
            "dev_cold_item_recall_pool": None,
            "test_cold_item_recall_pool": None,
        },
        {
            "stage": "L3_binary_logloss",
            "short_label": "L3 LGBM",
            "candidate_pool_k": 100,
            "dev_map_at_12": l3_v_103["map_at_12"],
            "test_map_at_12": l3_v_104["map_at_12"],
            "dev_recall_at_12": l3_v_103["recall_at_12"],
            "test_recall_at_12": l3_v_104["recall_at_12"],
            "dev_cand_recall": l3_v_103["candidate_recall_at_100"],
            "test_cand_recall": l3_v_104["candidate_recall_at_100"],
            "dev_cold_item_recall_12": l3_dev_eval["cold_start_item_recall_at_12"] if l3_dev_eval else None,
            "test_cold_item_recall_12": l3_test_eval["cold_start_item_recall_at_12"] if l3_test_eval else None,
            "dev_cold_item_recall_pool": l3_dev_eval["cold_start_item_recall_at_pool"] if l3_dev_eval else None,
            "test_cold_item_recall_pool": l3_test_eval["cold_start_item_recall_at_pool"] if l3_test_eval else None,
        },
        {
            "stage": "L4_feature_fusion",
            "short_label": "L4 Fusion(100)",
            "candidate_pool_k": 100,
            "dev_map_at_12": l4_dev_results["L4_feature_fusion"]["map_at_12"],
            "test_map_at_12": l4_test_eval["map_at_12"] if best_l4_name == "L4_feature_fusion" else None,
            "dev_recall_at_12": l4_dev_results["L4_feature_fusion"]["recall_at_12"],
            "test_recall_at_12": l4_test_eval["recall_at_12"] if best_l4_name == "L4_feature_fusion" else None,
            "dev_cand_recall": _extract_cand_recall(l4_dev_results["L4_feature_fusion"]),
            "test_cand_recall": _extract_cand_recall(l4_test_eval) if best_l4_name == "L4_feature_fusion" else None,
            "dev_cold_item_recall_12": l4_dev_results["L4_feature_fusion"]["cold_start_item_recall_at_12"],
            "test_cold_item_recall_12": l4_test_eval["cold_start_item_recall_at_12"] if best_l4_name == "L4_feature_fusion" else None,
            "dev_cold_item_recall_pool": l4_dev_results["L4_feature_fusion"]["cold_start_item_recall_at_pool"],
            "test_cold_item_recall_pool": l4_test_eval["cold_start_item_recall_at_pool"] if best_l4_name == "L4_feature_fusion" else None,
        },
        {
            "stage": "L4_expanded_120",
            "short_label": "L4 Exp(120)",
            "candidate_pool_k": 120,
            "dev_map_at_12": l4_dev_results["L4_expanded_120"]["map_at_12"],
            "test_map_at_12": l4_test_eval["map_at_12"] if best_l4_name == "L4_expanded_120" else None,
            "dev_recall_at_12": l4_dev_results["L4_expanded_120"]["recall_at_12"],
            "test_recall_at_12": l4_test_eval["recall_at_12"] if best_l4_name == "L4_expanded_120" else None,
            "dev_cand_recall": _extract_cand_recall(l4_dev_results["L4_expanded_120"]),
            "test_cand_recall": _extract_cand_recall(l4_test_eval) if best_l4_name == "L4_expanded_120" else None,
            "dev_cold_item_recall_12": l4_dev_results["L4_expanded_120"]["cold_start_item_recall_at_12"],
            "test_cold_item_recall_12": l4_test_eval["cold_start_item_recall_at_12"] if best_l4_name == "L4_expanded_120" else None,
            "dev_cold_item_recall_pool": l4_dev_results["L4_expanded_120"]["cold_start_item_recall_at_pool"],
            "test_cold_item_recall_pool": l4_test_eval["cold_start_item_recall_at_pool"] if best_l4_name == "L4_expanded_120" else None,
        },
    ]

    _plot_final_progression(progression, beta_report, io_paths["figure"])

    yaml_updated = False
    if not smoke_test:
        yaml_updated = _update_yaml_beta_if_changed(
            Path("configs/model_config.yaml"), beta_report["selected_beta"]
        )

    final_report = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "device": str(device),
        "n_jobs": int(n_jobs),
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "item_embeddings_export": item_emb_report,
        "user_tower_onnx": onnx_report,
        "qdrant_update": qdrant_report,
        "out_of_time_pre100": {
            "checkpoint_path": pre100_ckpt.as_posix(),
            "train_info": pre100_info,
        },
        "candidate_features_l4_summary": l4_pool_summary,
        "l4_model_selection_dev103": l4_dev_results,
        "selected_l4_model": best_l4_name,
        "l4_beats_l3_on_dev103": l4_beats_l3_dev,
        "saved_l4_model_path": saved_l4_model_path.as_posix(),
        "l3_backup_path": io_paths["lgbm_l3_backup"].as_posix() if io_paths["lgbm_l3_backup"].exists() else None,
        "l4_final_test_holdout_104": {best_l4_name: l4_test_eval},
        "l3_reference_with_cold_items": {"dev_103": l3_dev_eval, "test_104": l3_test_eval},
        "l4_shap_ranks": {
            "sample_size": shap_l4["sample_size"],
            "figure_path": shap_l4["figure_path"],
            "tt_score": shap_lookup.get("tt_score"),
            "src_twotower_rank": shap_lookup.get("src_twotower_rank"),
            "visual_affinity_score": shap_lookup.get("visual_affinity_score"),
            "als_score": shap_lookup.get("als_score"),
            "top_10_features": shap_l4["feature_importance_24"][:10],
        },
        "visual_search_beta_tuning": {
            **beta_report,
            "model_config_yaml_updated": yaml_updated,
        },
        "two_tower_standalone_reference": tt_rep.get("variants", {}).get("id_meta_visual"),
        "progression_l0_to_l4": progression,
        "figure_path": io_paths["figure"].as_posix(),
    }

    io_paths["report"].parent.mkdir(parents=True, exist_ok=True)
    io_paths["report"].write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[TASK-REC-06] Final comparison report saved to {io_paths['report']}")
    return final_report


def _patch_pool_k_block(block: dict[str, Any], pool_k: int) -> None:
    """Fix P0-3 schema on a single evaluation metric dict."""
    val = block.pop("candidate_recall_at_100", None) if pool_k != 100 else block.get("candidate_recall_at_100")
    if val is None:
        val = block.get("candidate_recall_at_pool", block.get(f"candidate_recall_at_{pool_k}"))
    block["candidate_pool_k"] = int(pool_k)
    if val is not None:
        block["candidate_recall_at_pool"] = val
        block[f"candidate_recall_at_{int(pool_k)}"] = val


def _patch_l4_report_pool_k_schema(report: dict[str, Any]) -> dict[str, Any]:
    """Patch `L4_expanded_120` and `progression_l0_to_l4` pool-K keys in `recsys_final_comparison.json` (P0-3)."""
    dev_sel = report.get("l4_model_selection_dev103")
    if isinstance(dev_sel, dict):
        if isinstance(dev_sel.get("L4_feature_fusion"), dict):
            _patch_pool_k_block(dev_sel["L4_feature_fusion"], 100)
        if isinstance(dev_sel.get("L4_expanded_120"), dict):
            _patch_pool_k_block(dev_sel["L4_expanded_120"], 120)

    test_holdout = report.get("l4_final_test_holdout_104")
    if isinstance(test_holdout, dict) and isinstance(test_holdout.get("L4_expanded_120"), dict):
        _patch_pool_k_block(test_holdout["L4_expanded_120"], 120)

    prog = report.get("progression_l0_to_l4")
    if isinstance(prog, list):
        for row in prog:
            if isinstance(row, dict):
                row["candidate_pool_k"] = 120 if row.get("stage") == "L4_expanded_120" else 100
    return report


def run_beta_sweep_only(
    smoke_test: bool = False,
    output_override: str | None = None,
    fig_override: str | None = None,
) -> dict[str, Any]:
    """Run ONLY P0-1 beta sweep + P0-3 schema patch on existing report without re-training or touching Qdrant."""
    paths = get_paths_config()
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    prod_report_path = Path(paths["reports"]["tables_dir"]) / "recsys_final_comparison.json"
    if not prod_report_path.exists():
        raise FileNotFoundError(
            f"Existing report '{prod_report_path}' not found; cannot run --beta-sweep-only."
        )
    final_report = json.loads(prod_report_path.read_text(encoding="utf-8"))

    io_paths = resolve_l4_integration_paths(
        paths=paths,
        smoke_test=smoke_test,
        output_override=output_override,
        fig_override=fig_override,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TASK-REC-06 --beta-sweep-only] Device={device}, mode={'smoke' if smoke_test else 'full'}")

    best_model, vocab, _ = load_two_tower_checkpoint(io_paths["two_tower_best_pt"], device=device)
    age_idx_arr = _load_customer_age_idx(io_paths["silver_customers"], vocab["age_to_idx"])
    item_vecs_best_gpu = _encode_catalog_vectors(best_model, vocab, device=device)

    beta_report = tune_visual_search_beta(
        best_model=best_model,
        vocab=vocab,
        item_vecs_gpu=item_vecs_best_gpu,
        io_paths=io_paths,
        age_idx_arr=age_idx_arr,
        device=device,
        seed=seed,
        smoke_test=smoke_test,
    )
    del best_model, item_vecs_best_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    _patch_l4_report_pool_k_schema(final_report)
    yaml_updated = False
    if not smoke_test:
        yaml_updated = _update_yaml_beta_if_changed(
            Path("configs/model_config.yaml"), beta_report["selected_beta"]
        )

    final_report["visual_search_beta_tuning"] = {
        **beta_report,
        "model_config_yaml_updated": yaml_updated,
    }
    final_report["beta_sweep_only_updated_utc"] = datetime.now(timezone.utc).isoformat()
    if smoke_test:
        final_report["mode"] = "smoke_beta_sweep_only"

    _plot_final_progression(
        final_report["progression_l0_to_l4"], beta_report, io_paths["figure"]
    )
    io_paths["report"].parent.mkdir(parents=True, exist_ok=True)
    io_paths["report"].write_text(
        json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[TASK-REC-06 --beta-sweep-only] Saved {io_paths['report']} "
        f"(selected_beta={beta_report['selected_beta']}, MRR@12={beta_report['selected_metrics']['mrr_at_12']:.6f})"
    )
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TASK-REC-06: Export Two-Tower ONNX/Parquet, Update Qdrant, Integrate L4 & Tune Beta."
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--skip-qdrant", action="store_true")
    parser.add_argument("--beta-sweep-only", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--fig-out", type=str, default=None)
    args = parser.parse_args()

    if args.beta_sweep_only:
        run_beta_sweep_only(
            smoke_test=args.smoke_test,
            output_override=args.output,
            fig_override=args.fig_out,
        )
        return

    run_l4_integration_pipeline(
        smoke_test=args.smoke_test,
        n_jobs=args.n_jobs,
        skip_qdrant=args.skip_qdrant,
        output_override=args.output,
        fig_override=args.fig_out,
    )


if __name__ == "__main__":
    main()
