"""TASK-CV-05B: Train Multi-Task Fashion Attribute & Metric Learning Head + GATE-CV-3 Evaluation.

Runs 100% locally on Laptop RTX 4060 (0 CU) using pre-extracted `FashionSigLIP` embeddings:
- Part A: 4-attribute classification (Top-1, Top-3, Macro-F1 seen-in-train, Weighted-F1) + Error Analysis.
- Part B: Stage 3 -> Stage 3.5 Top-50 Visual Re-ranking on H&M Val (7,636) and Final Test (7,966).
- Part C: Cross-domain Unfiltered CatConsistency@10 check on 500 Fashionpedia GT crops (>= 32x32 px).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.cv.attribute_metric_head import (
    MultiTaskFashionAttrMetricHead,
    MultiTaskLoss,
    PKGroupBatchSampler,
    compute_capped_inverse_sqrt_weights,
    export_attr_metric_head_to_onnx,
    verify_attr_metric_head_onnx,
)
from src.metrics.cv_metrics import cat_consistency_at_k
from src.utils.config import get_class_mapping_config, get_model_config, get_paths_config
from src.utils.seed import seed_everything

ATTR_COLUMNS: dict[str, str] = {
    "product_type": "product_type_name",
    "colour": "colour_group_name",
    "pattern": "graphical_appearance_name",
    "index_group": "index_group_name",
}


def resolve_attr_metric_output_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> dict[str, Path]:
    """Resolve production vs isolated smoke-test artifact paths (Finding A03)."""
    prod_report = Path(paths["reports"]["tables_dir"]) / "cv_attr_metric_eval.json"
    prod_pt = Path(paths["models"].get("attr_metric_head_pt", "models/fashion_attr_metric_head.pt"))
    prod_onnx = Path(
        paths["models"].get("attr_metric_head_onnx", "models/fashion_attr_metric_head.onnx")
    )
    prod_fig = Path(paths["reports"]["figures_dir"]) / "cv_attr_metric_tradeoff.png"
    splits_dir = Path(paths["splits"]["hm_product_split"]).parent
    prod_fp_cache = splits_dir / "fashionpedia_val_gt_crops_500_emb.parquet"

    if not smoke_test:
        return {
            "report": Path(output_override) if output_override else prod_report,
            "pt_model": prod_pt,
            "onnx_model": prod_onnx,
            "figure": prod_fig,
            "fp_cache": prod_fp_cache,
        }

    smoke_dir = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke")) / "attr_metric_smoke"
    out_report = Path(output_override) if output_override else (smoke_dir / "cv_attr_metric_eval_smoke.json")

    protected = {p.resolve() for p in (prod_report, prod_pt, prod_onnx, prod_fig, prod_fp_cache)}
    if out_report.resolve() in protected:
        raise ValueError(
            f"Safety violation (A03): smoke run cannot overwrite production artifact '{out_report}'."
        )
    return {
        "report": out_report,
        "pt_model": smoke_dir / "fashion_attr_metric_head_smoke.pt",
        "onnx_model": smoke_dir / "fashion_attr_metric_head_smoke.onnx",
        "figure": smoke_dir / "cv_attr_metric_tradeoff_smoke.png",
        "fp_cache": smoke_dir / "fashionpedia_val_gt_crops_smoke_emb.parquet",
    }


def evaluate_gate_cv3(
    delta_val_i2i_tc_pp: float,
    delta_fp_cat_consistency_pp: float,
    attr_metrics_valid: bool = True,
    min_i2i_tc_gain_pp: float = 3.0,
    max_cat_consistency_drop_pp: float = 1.0,
) -> dict[str, Any]:
    """Evaluate `GATE-CV-3` acceptance criteria on Val in-domain + Fashionpedia OOD guard."""
    passed_indomain = float(delta_val_i2i_tc_pp) >= float(min_i2i_tc_gain_pp)
    passed_ood_guard = float(delta_fp_cat_consistency_pp) >= -abs(float(max_cat_consistency_drop_pp))
    passed = bool(passed_indomain and passed_ood_guard and attr_metrics_valid)

    if passed:
        decision = "PASS"
    elif passed_indomain and not passed_ood_guard:
        decision = "FAIL_OOD"
    elif not passed_indomain and passed_ood_guard:
        decision = "FAIL_INDOMAIN"
    else:
        decision = "FAIL_BOTH"

    return {
        "delta_val_i2i_tc_pp": round(float(delta_val_i2i_tc_pp), 4),
        "delta_fp_cat_consistency_pp": round(float(delta_fp_cat_consistency_pp), 4),
        "min_i2i_tc_gain_pp": float(min_i2i_tc_gain_pp),
        "max_cat_consistency_drop_pp": float(max_cat_consistency_drop_pp),
        "attr_metrics_valid": bool(attr_metrics_valid),
        "passed_indomain": passed_indomain,
        "passed_ood_guard": passed_ood_guard,
        "passed": passed,
        "decision": decision,
    }


def _l2_normalize_np(arr: np.ndarray) -> np.ndarray:
    arr_f = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr_f, axis=-1, keepdims=True)
    return arr_f / np.maximum(norms, 1e-12)


def _load_hm_embeddings_and_metadata(
    split_parquet: Path,
    emb_parquet: Path,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, list[str]]]:
    """Load and inner-join H&M catalog metadata with 768-d FashionSigLIP embeddings."""
    df_split = pd.read_parquet(split_parquet)
    df_split["article_id"] = df_split["article_id"].astype(str)

    # Build full-catalog alphabetically sorted vocabs (131 / 50 / 30 / 5) to handle unseen split classes.
    vocabs: dict[str, list[str]] = {}
    for key, col in ATTR_COLUMNS.items():
        vocabs[key] = sorted(df_split[col].fillna("Unknown").astype(str).unique().tolist())

    df_emb = pd.read_parquet(emb_parquet, columns=["article_id", "visual_emb"])
    df_emb["article_id"] = df_emb["article_id"].astype(str)

    df = (
        df_split[df_split["has_image"] == True]  # noqa: E712
        .merge(df_emb, on="article_id", how="inner")
        .sort_values("article_id", kind="mergesort")
        .reset_index(drop=True)
    )
    emb_mat = _l2_normalize_np(np.stack(df["visual_emb"].to_numpy()).astype(np.float32))
    df = df.drop(columns=["visual_emb"])

    for key, col in ATTR_COLUMNS.items():
        val_to_id = {v: i for i, v in enumerate(vocabs[key])}
        df[f"{key}_id"] = df[col].fillna("Unknown").astype(str).map(val_to_id).astype(np.int64)

    pcode_vals = sorted(df["product_code"].astype(str).unique().tolist())
    pcode_to_id = {v: i for i, v in enumerate(pcode_vals)}
    df["product_code_id"] = df["product_code"].astype(str).map(pcode_to_id).astype(np.int64)

    n_colours = len(vocabs["colour"])
    df["tc_group_id"] = df["product_type_id"] * n_colours + df["colour_id"]
    return df, emb_mat, vocabs


def _compute_attr_classification_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    train_seen_mask: np.ndarray,
    vocab: Sequence[str],
    include_top_confusions: bool = False,
) -> dict[str, Any]:
    preds = np.argmax(logits, axis=1)
    top1_acc = float(np.mean(preds == targets))
    k3 = min(3, logits.shape[1])
    top3_idx = np.argsort(-logits, axis=1)[:, :k3]
    top3_acc = float(np.mean([targets[i] in top3_idx[i] for i in range(len(targets))]))

    n_cls = len(vocab)
    tp = np.zeros(n_cls, dtype=np.float64)
    fp = np.zeros(n_cls, dtype=np.float64)
    fn = np.zeros(n_cls, dtype=np.float64)
    support = np.bincount(targets, minlength=n_cls).astype(np.float64)

    for c in range(n_cls):
        pred_c = preds == c
        true_c = targets == c
        tp[c] = float(np.sum(pred_c & true_c))
        fp[c] = float(np.sum(pred_c & ~true_c))
        fn[c] = float(np.sum(~pred_c & true_c))

    denom = 2.0 * tp + fp + fn
    f1_per_cls = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1e-12), 0.0)

    seen_eval_mask = train_seen_mask & (support > 0)
    macro_f1_seen = float(np.mean(f1_per_cls[seen_eval_mask])) if seen_eval_mask.any() else 0.0
    weighted_f1 = float(np.sum(f1_per_cls * support) / max(1.0, float(support.sum())))

    res: dict[str, Any] = {
        "num_samples": int(len(targets)),
        "num_total_classes": int(n_cls),
        "num_classes_present_in_split": int(np.sum(support > 0)),
        "num_classes_seen_in_train_and_split": int(np.sum(seen_eval_mask)),
        "top1_acc": round(top1_acc, 6),
        "top3_acc": round(top3_acc, 6),
        "macro_f1_seen_in_train": round(macro_f1_seen, 6),
        "weighted_f1": round(weighted_f1, 6),
    }

    if include_top_confusions:
        conf_pairs: Counter[tuple[str, str]] = Counter()
        for t_idx, p_idx in zip(targets.tolist(), preds.tolist()):
            if t_idx != p_idx:
                conf_pairs[(str(vocab[t_idx]), str(vocab[p_idx]))] += 1
        res["top5_confusions"] = [
            {"true_label": t_lbl, "predicted_label": p_lbl, "count": cnt}
            for (t_lbl, p_lbl), cnt in conf_pairs.most_common(5)
        ]
    return res


@torch.no_grad()
def _infer_head_outputs_batched(
    head: MultiTaskFashionAttrMetricHead,
    embs: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, np.ndarray]:
    head.eval()
    n = len(embs)
    probs_type = []
    probs_colour = []
    probs_pattern = []
    probs_index = []
    logits_type = []
    logits_colour = []
    logits_pattern = []
    logits_index = []
    deltas = []

    for start in range(0, n, batch_size):
        xb = torch.from_numpy(embs[start : start + batch_size]).to(device)
        out = head(xb, alpha=1.0)
        lt = out["logits_product_type"].cpu()
        lc = out["logits_colour"].cpu()
        lp = out["logits_pattern"].cpu()
        li = out["logits_index_group"].cpu()

        logits_type.append(lt.numpy())
        logits_colour.append(lc.numpy())
        logits_pattern.append(lp.numpy())
        logits_index.append(li.numpy())

        probs_type.append(torch.softmax(lt, dim=-1).numpy())
        probs_colour.append(torch.softmax(lc, dim=-1).numpy())
        probs_pattern.append(torch.softmax(lp, dim=-1).numpy())
        probs_index.append(torch.softmax(li, dim=-1).numpy())
        deltas.append(out["metric_delta"].cpu().numpy())

    return {
        "logits_product_type": np.vstack(logits_type),
        "logits_colour": np.vstack(logits_colour),
        "logits_pattern": np.vstack(logits_pattern),
        "logits_index_group": np.vstack(logits_index),
        "probs_product_type": np.vstack(probs_type),
        "probs_colour": np.vstack(probs_colour),
        "probs_pattern": np.vstack(probs_pattern),
        "probs_index_group": np.vstack(probs_index),
        "metric_delta": np.vstack(deltas),
    }


def _compute_refined_from_delta(orig_embs: np.ndarray, deltas: np.ndarray, alpha: float) -> np.ndarray:
    x_norm = _l2_normalize_np(orig_embs)
    if float(alpha) == 0.0:
        return x_norm
    adapted = _l2_normalize_np(x_norm + deltas)
    return _l2_normalize_np((1.0 - float(alpha)) * x_norm + float(alpha) * adapted)


def _prepare_hm_split_top50_cache(
    df_split: pd.DataFrame,
    orig_embs: np.ndarray,
    head_outputs: dict[str, np.ndarray],
    top_n: int = 50,
) -> dict[str, Any]:
    """Precompute exact baseline Top-10 + Top-50 candidate matrices for fast Stage 3.5 reranking."""
    n = len(df_split)
    k_top = min(int(top_n), n - 1)
    k_eval = min(10, n - 1)

    sim_orig = orig_embs @ orig_embs.T
    np.fill_diagonal(sim_orig, -np.inf)

    # Use exact argsort(..., kind='mergesort') matching `src/cv/benchmark_zeroshot.py`
    top_n_idx = np.argsort(-sim_orig, axis=1, kind="mergesort")[:, :k_top]
    orig_sim_topn = np.take_along_axis(sim_orig, top_n_idx, axis=1).astype(np.float32)

    type_ids = df_split["product_type_id"].to_numpy(dtype=np.int64)
    colour_ids = df_split["colour_id"].to_numpy(dtype=np.int64)
    pattern_ids = df_split["pattern_id"].to_numpy(dtype=np.int64)
    index_ids = df_split["index_group_id"].to_numpy(dtype=np.int64)
    det_classes = df_split["detector_class"].astype(str).to_numpy()

    tc_pairs = list(zip(type_ids.tolist(), colour_ids.tolist()))
    tc_counts = Counter(tc_pairs)
    det_counts = Counter(det_classes.tolist())

    valid_tc = np.asarray([tc_counts[tc] >= 2 for tc in tc_pairs], dtype=bool)
    valid_det = np.asarray([det_counts[dc] >= 2 for dc in det_classes.tolist()], dtype=bool)

    cand_type_topn = type_ids[top_n_idx]
    cand_colour_topn = colour_ids[top_n_idx]
    cand_pattern_topn = pattern_ids[top_n_idx]
    cand_index_topn = index_ids[top_n_idx]
    cand_det_topn = det_classes[top_n_idx]

    match_tc_topn = (cand_type_topn == type_ids[:, None]) & (cand_colour_topn == colour_ids[:, None])
    match_det_topn = cand_det_topn == det_classes[:, None]

    # Pre-extract query probabilities for each candidate in Top-N
    p_type_topn = np.take_along_axis(head_outputs["probs_product_type"], cand_type_topn, axis=1)
    p_colour_topn = np.take_along_axis(head_outputs["probs_colour"], cand_colour_topn, axis=1)
    p_pattern_topn = np.take_along_axis(head_outputs["probs_pattern"], cand_pattern_topn, axis=1)
    p_index_topn = np.take_along_axis(head_outputs["probs_index_group"], cand_index_topn, axis=1)

    base_tc = float(np.mean(match_tc_topn[valid_tc, :k_eval].sum(axis=1) / float(k_eval))) if valid_tc.any() else 0.0
    base_det = float(np.mean(match_det_topn[valid_det, :k_eval].sum(axis=1) / float(k_eval))) if valid_det.any() else 0.0

    return {
        "n": n,
        "k_eval": k_eval,
        "top_n_idx": top_n_idx,
        "orig_sim_topn": orig_sim_topn,
        "p_type_topn": p_type_topn,
        "p_colour_topn": p_colour_topn,
        "p_pattern_topn": p_pattern_topn,
        "p_index_topn": p_index_topn,
        "match_tc_topn": match_tc_topn,
        "match_det_topn": match_det_topn,
        "valid_tc": valid_tc,
        "valid_det": valid_det,
        "baseline_zeroshot": {
            "i2i_precision_at_10_type_colour": round(base_tc, 6),
            "valid_i2i_type_colour_queries": int(np.sum(valid_tc)),
            "i2i_precision_at_10_detector_class": round(base_det, 6),
            "valid_i2i_detector_queries": int(np.sum(valid_det)),
        },
    }


def _score_hm_rerank_config(
    cache: dict[str, Any],
    orig_embs: np.ndarray,
    metric_delta: np.ndarray,
    alpha: float,
    weights: dict[str, float],
) -> dict[str, float]:
    """Evaluate Stage 3.5 reranker over cached Top-N candidates (matches `rerank_visual_candidates`)."""
    top_n_idx = cache["top_n_idx"]
    k_eval = int(cache["k_eval"])

    scores = float(weights.get("vis", 1.0)) * cache["orig_sim_topn"]
    w_metric = float(weights.get("metric", 0.0))
    if w_metric != 0.0:
        refined = _compute_refined_from_delta(orig_embs, metric_delta, alpha=alpha)
        metric_sim_topn = np.einsum("nd,nkd->nk", refined, refined[top_n_idx]).astype(np.float32)
        scores = scores + w_metric * metric_sim_topn

    scores = (
        scores
        + float(weights.get("product_type", 0.0)) * cache["p_type_topn"]
        + float(weights.get("colour", 0.0)) * cache["p_colour_topn"]
        + float(weights.get("pattern", 0.0)) * cache["p_pattern_topn"]
        + float(weights.get("index_group", 0.0)) * cache["p_index_topn"]
    )

    local_order = np.argsort(-scores, axis=1, kind="mergesort")[:, :k_eval]
    sel_tc = np.take_along_axis(cache["match_tc_topn"], local_order, axis=1)
    sel_det = np.take_along_axis(cache["match_det_topn"], local_order, axis=1)

    valid_tc = cache["valid_tc"]
    valid_det = cache["valid_det"]
    i2i_tc = float(np.mean(sel_tc[valid_tc].sum(axis=1) / float(k_eval))) if valid_tc.any() else 0.0
    i2i_det = float(np.mean(sel_det[valid_det].sum(axis=1) / float(k_eval))) if valid_det.any() else 0.0
    return {
        "i2i_precision_at_10_type_colour": round(i2i_tc, 6),
        "i2i_precision_at_10_detector_class": round(i2i_det, 6),
    }


def _load_or_extract_fashionpedia_gt_crops(
    fp_val_dir: Path,
    cache_path: Path,
    num_crops: int,
    seed: int,
    min_box_px: int = 32,
) -> tuple[np.ndarray, list[str]]:
    """Sample deterministic GT crops (>=32x32 px) from Fashionpedia val and cache FashionSigLIP embeddings."""
    if cache_path.exists():
        df_c = pd.read_parquet(cache_path)
        if len(df_c) >= num_crops:
            df_c = df_c.iloc[:num_crops].reset_index(drop=True)
            embs = _l2_normalize_np(np.stack(df_c["visual_emb"].to_numpy()).astype(np.float32))
            return embs, df_c["gt_class"].astype(str).tolist()

    class_cfg = get_class_mapping_config()
    id_to_class = {int(k): str(v) for k, v in class_cfg["detector_classes"].items()}

    img_dir = fp_val_dir / "images" / "val"
    lbl_dir = fp_val_dir / "labels" / "val"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(
            f"Missing Fashionpedia val images/labels in '{fp_val_dir}'. Run prepare_fashionpedia.py first."
        )

    candidates: list[tuple[Path, int, tuple[int, int, int, int]]] = []
    for lbl_file in sorted(lbl_dir.glob("*.txt")):
        img_file = img_dir / f"{lbl_file.stem}.jpg"
        if not img_file.exists():
            continue
        lines = [ln.strip() for ln in lbl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        with Image.open(img_file) as im:
            w, h = im.size
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            x1 = max(0, int(round((cx - bw / 2.0) * w)))
            y1 = max(0, int(round((cy - bh / 2.0) * h)))
            x2 = min(w, int(round((cx + bw / 2.0) * w)))
            y2 = min(h, int(round((cy + bh / 2.0) * h)))
            if (x2 - x1) >= min_box_px and (y2 - y1) >= min_box_px and cls_id in id_to_class:
                candidates.append((img_file, cls_id, (x1, y1, x2, y2)))

    if len(candidates) < num_crops:
        raise RuntimeError(f"Found only {len(candidates)} GT crops >= {min_box_px}px, need {num_crops}.")

    rng = np.random.default_rng(seed)
    chosen_idx = sorted(rng.choice(len(candidates), size=num_crops, replace=False).tolist())

    crop_imgs: list[Image.Image] = []
    gt_classes: list[str] = []
    for idx in chosen_idx:
        img_file, cls_id, box = candidates[idx]
        with Image.open(img_file) as im:
            crop_imgs.append(im.convert("RGB").crop(box))
        gt_classes.append(id_to_class[cls_id])

    from src.cv.embedder import MultimodalEmbedder

    embedder = MultimodalEmbedder(candidate_key="fashion_siglip", device="cuda")
    embedder.load()
    vecs_list: list[np.ndarray] = []
    for start in range(0, len(crop_imgs), 64):
        vecs_list.append(embedder.encode_images(crop_imgs[start : start + 64]))
    embedder.unload()

    embs = _l2_normalize_np(np.vstack(vecs_list))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(
        {
            "crop_idx": list(range(len(gt_classes))),
            "gt_class": gt_classes,
            "visual_emb": [vec.tolist() for vec in embs],
        }
    )
    df_out.to_parquet(cache_path, index=False)
    return embs, gt_classes


def _evaluate_fashionpedia_unfiltered_cat_consistency(
    fp_embs: np.ndarray,
    fp_gt_classes: Sequence[str],
    fp_head_outputs: dict[str, np.ndarray],
    hm_df_all: pd.DataFrame,
    hm_embs_all: np.ndarray,
    hm_head_outputs_all: dict[str, np.ndarray],
    alpha: float,
    weights: dict[str, float],
    top_n: int = 50,
    k_eval: int = 10,
) -> float:
    """Measure Unfiltered CatConsistency@10 on Fashionpedia GT crops against all 105K H&M items."""
    class_cfg = get_class_mapping_config()
    det_to_hm = {
        str(k): set(v) for k, v in class_cfg["detector_to_hm_product_types"].items()
    }

    sim_orig = fp_embs @ hm_embs_all.T  # (N_fp, 105099)
    top_n_idx = np.argsort(-sim_orig, axis=1, kind="mergesort")[:, :top_n]
    scores = float(weights.get("vis", 1.0)) * np.take_along_axis(sim_orig, top_n_idx, axis=1)

    w_metric = float(weights.get("metric", 0.0))
    if w_metric != 0.0:
        q_ref = _compute_refined_from_delta(fp_embs, fp_head_outputs["metric_delta"], alpha=alpha)
        c_ref = _compute_refined_from_delta(hm_embs_all, hm_head_outputs_all["metric_delta"], alpha=alpha)
        metric_sim = np.einsum("nd,nkd->nk", q_ref, c_ref[top_n_idx])
        scores = scores + w_metric * metric_sim

    hm_type_ids = hm_df_all["product_type_id"].to_numpy(dtype=np.int64)
    hm_colour_ids = hm_df_all["colour_id"].to_numpy(dtype=np.int64)
    hm_pattern_ids = hm_df_all["pattern_id"].to_numpy(dtype=np.int64)
    hm_index_ids = hm_df_all["index_group_id"].to_numpy(dtype=np.int64)

    for attr_key, prob_key, hm_ids in (
        ("product_type", "probs_product_type", hm_type_ids),
        ("colour", "probs_colour", hm_colour_ids),
        ("pattern", "probs_pattern", hm_pattern_ids),
        ("index_group", "probs_index_group", hm_index_ids),
    ):
        w_a = float(weights.get(attr_key, 0.0))
        if w_a != 0.0:
            p_cand = np.take_along_axis(fp_head_outputs[prob_key], hm_ids[top_n_idx], axis=1)
            scores = scores + w_a * p_cand

    local_order = np.argsort(-scores, axis=1, kind="mergesort")[:, :k_eval]
    final_idx = np.take_along_axis(top_n_idx, local_order, axis=1)
    hm_ptype_names = hm_df_all["product_type_name"].astype(str).to_numpy()

    cons_scores = [
        cat_consistency_at_k(
            retrieved_product_types=hm_ptype_names[final_idx[i]].tolist(),
            allowed_product_types=det_to_hm[fp_gt_classes[i]],
            k=k_eval,
        )
        for i in range(len(fp_gt_classes))
    ]
    return round(float(np.mean(cons_scores)), 6)


def _plot_tradeoff_curve(
    curve_rows: list[dict[str, Any]],
    baseline_fp_cc: float,
    max_drop_pp: float,
    out_fig_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alphas = [r["alpha"] for r in curve_rows]
    hm_tc = [r["val_i2i_type_colour"] * 100.0 for r in curve_rows]
    fp_cc = [r["fashionpedia_cat_consistency_10"] * 100.0 for r in curve_rows]
    threshold_line = baseline_fp_cc * 100.0 - max_drop_pp

    fig, ax1 = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    color1 = "#1f77b4"
    ax1.set_xlabel("Residual Metric Blending Coefficient (alpha)")
    ax1.set_ylabel("H&M Val I2I P@10 (type+colour) [%]", color=color1)
    l1 = ax1.plot(alphas, hm_tc, marker="o", linewidth=2.2, color=color1, label="H&M Val I2I P@10 (type+colour)")
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    color2 = "#d62728"
    ax2.set_ylabel("Fashionpedia Unfiltered CatConsistency@10 [%]", color=color2)
    l2 = ax2.plot(alphas, fp_cc, marker="s", linewidth=2.2, color=color2, label="Fashionpedia CatConsistency@10")
    l3 = ax2.axhline(
        threshold_line,
        color="#ff7f0e",
        linestyle=":",
        linewidth=1.8,
        label=f"GATE-CV-3 OOD Guard (-{max_drop_pp:.1f} pp)",
    )
    ax2.tick_params(axis="y", labelcolor=color2)

    lines = l1 + l2 + [l3]
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="lower right", framealpha=0.92, fontsize=8.5)
    plt.title("Stage 2.5/3.5 Trade-off Curve: In-Domain Precision vs OOD Category Consistency")
    fig.tight_layout()
    out_fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig_path, dpi=150)
    plt.close(fig)


def train_and_evaluate_attr_metric_head(
    smoke_test: bool = False,
    limit_train: int | None = None,
    limit_val: int | None = None,
    epochs: int | None = None,
    fp_crops: int | None = None,
    output_override: str | None = None,
) -> dict[str, Any]:
    """Train MultiTaskFashionAttrMetricHead and execute full 3-part GATE-CV-3 evaluation."""
    t_start = time.perf_counter()
    paths = get_paths_config()
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    head_cfg = model_cfg["cv"]["attribute_metric_head"]
    out_paths = resolve_attr_metric_output_paths(
        paths, smoke_test=smoke_test, output_override=output_override
    )

    if smoke_test:
        limit_train = 2000 if limit_train is None else limit_train
        limit_val = 400 if limit_val is None else limit_val
        epochs = 2 if epochs is None else epochs
        fp_crops = 40 if fp_crops is None else fp_crops
    else:
        epochs = int(head_cfg["epochs"]) if epochs is None else epochs
        fp_crops = int(head_cfg["fashionpedia_guard_crops"]) if fp_crops is None else fp_crops

    split_parquet = Path(paths["splits"]["hm_product_split"])
    emb_parquet = Path(paths["lakehouse"]["gold"]["visual_embeddings"])
    df_all, emb_all, vocabs = _load_hm_embeddings_and_metadata(split_parquet, emb_parquet)

    train_mask = (df_all["split"] == "train").to_numpy()
    val_mask = (df_all["split"] == "val").to_numpy()
    test_mask = (df_all["split"] == "test").to_numpy()

    df_train = df_all[train_mask].reset_index(drop=True)
    emb_train = emb_all[train_mask]
    df_val = df_all[val_mask].reset_index(drop=True)
    emb_val = emb_all[val_mask]
    df_test = df_all[test_mask].reset_index(drop=True)
    emb_test = emb_all[test_mask]

    if limit_train is not None and limit_train < len(df_train):
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(df_train), size=limit_train, replace=False).tolist())
        df_train = df_train.iloc[idx].reset_index(drop=True)
        emb_train = emb_train[idx]
    if limit_val is not None and limit_val < len(df_val):
        df_val = df_val.iloc[:limit_val].reset_index(drop=True)
        emb_val = emb_val[:limit_val]
        df_test = df_test.iloc[:limit_val].reset_index(drop=True)
        emb_test = emb_test[:limit_val]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[TASK-CV-05B] Training MultiTaskFashionAttrMetricHead on {device} "
        f"(train={len(df_train)}, val={len(df_val)}, test={len(df_test)}, epochs={epochs})..."
    )

    n_type = len(vocabs["product_type"])
    n_colour = len(vocabs["colour"])
    n_pattern = len(vocabs["pattern"])
    n_index = len(vocabs["index_group"])

    train_type_counts = np.bincount(df_train["product_type_id"].to_numpy(), minlength=n_type)
    train_seen_masks = {
        "product_type": train_type_counts > 0,
        "colour": np.bincount(df_train["colour_id"].to_numpy(), minlength=n_colour) > 0,
        "pattern": np.bincount(df_train["pattern_id"].to_numpy(), minlength=n_pattern) > 0,
        "index_group": np.bincount(df_train["index_group_id"].to_numpy(), minlength=n_index) > 0,
    }

    head = MultiTaskFashionAttrMetricHead(
        input_dim=int(head_cfg["input_dim"]),
        hidden_dim=int(head_cfg["hidden_dim"]),
        num_product_types=n_type,
        num_colours=n_colour,
        num_patterns=n_pattern,
        num_index_groups=n_index,
        dropout=float(head_cfg["dropout"]),
        input_noise_std=float(head_cfg["input_noise_std"]),
    ).to(device)
    param_count = sum(p.numel() for p in head.parameters())

    type_weights = compute_capped_inverse_sqrt_weights(
        df_train["product_type_id"].to_numpy(), num_classes=n_type
    ).to(device)
    criterion = MultiTaskLoss(
        loss_weights=head_cfg["loss_weights"],
        supcon_weight=float(head_cfg["supcon_loss_weight"]),
        supcon_temperature=float(head_cfg["supcon_temperature"]),
        label_smoothing=float(head_cfg["label_smoothing"]),
        product_type_class_weights=type_weights,
    ).to(device)

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(head_cfg["learning_rate"]),
        weight_decay=float(head_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    train_ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(emb_train, dtype=np.float32)),
        torch.from_numpy(df_train["product_type_id"].to_numpy(dtype=np.int64, copy=True)),
        torch.from_numpy(df_train["colour_id"].to_numpy(dtype=np.int64, copy=True)),
        torch.from_numpy(df_train["pattern_id"].to_numpy(dtype=np.int64, copy=True)),
        torch.from_numpy(df_train["index_group_id"].to_numpy(dtype=np.int64, copy=True)),
        torch.from_numpy(df_train["tc_group_id"].to_numpy(dtype=np.int64, copy=True)),
        torch.from_numpy(df_train["product_code_id"].to_numpy(dtype=np.int64, copy=True)),
    )
    batch_sampler = PKGroupBatchSampler(
        group_labels=df_train["tc_group_id"].to_numpy(dtype=np.int64),
        pk_groups_per_batch=int(head_cfg["pk_groups_per_batch"]),
        pk_samples_per_group=int(head_cfg["pk_samples_per_group"]),
        seed=seed,
    )
    train_loader = DataLoader(train_ds, batch_sampler=batch_sampler)

    best_score = -1.0
    best_epoch = 0
    patience = int(head_cfg["patience"])
    no_improve = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_train0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        head.train()
        ep_loss = 0.0
        n_batches = 0
        for bx, bt, bc, bp, bi, btc, bpcode in train_loader:
            bx = bx.to(device)
            bt = bt.to(device)
            bc = bc.to(device)
            bp = bp.to(device)
            bi = bi.to(device)
            btc = btc.to(device)
            bpcode = bpcode.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = head(bx, alpha=1.0)
            loss, _ = criterion(out, bt, bc, bp, bi, btc, product_code_ids=bpcode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=2.0)
            optimizer.step()
            ep_loss += float(loss.detach().item())
            n_batches += 1

        scheduler.step()
        val_out = _infer_head_outputs_batched(head, emb_val, device=device)
        val_type_acc = float(
            np.mean(np.argmax(val_out["logits_product_type"], axis=1) == df_val["product_type_id"].to_numpy())
        )
        val_col_acc = float(
            np.mean(np.argmax(val_out["logits_colour"], axis=1) == df_val["colour_id"].to_numpy())
        )
        # Early stop on balanced combination of fine-grained type + colour accuracy
        val_monitor = 0.65 * val_type_acc + 0.35 * val_col_acc
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(ep_loss / max(1, n_batches), 5),
                "val_type_top1": round(val_type_acc, 5),
                "val_colour_top1": round(val_col_acc, 5),
                "val_monitor_score": round(val_monitor, 5),
            }
        )
        if val_monitor > best_score:
            best_score = val_monitor
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  -> Early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    train_elapsed_sec = round(time.perf_counter() - t_train0, 3)
    train_peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if device.type == "cuda" else 0.0
    )

    assert best_state is not None
    head.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Part A: Multi-Task Attribute Recognition (Val & Test)
    val_out = _infer_head_outputs_batched(head, emb_val, device=device)
    test_out = _infer_head_outputs_batched(head, emb_test, device=device)

    attr_eval: dict[str, dict[str, Any]] = {"val": {}, "test": {}}
    for split_lbl, df_sp, out_sp in (("val", df_val, val_out), ("test", df_test, test_out)):
        for attr_key in ("product_type", "colour", "pattern", "index_group"):
            attr_eval[split_lbl][attr_key] = _compute_attr_classification_metrics(
                logits=out_sp[f"logits_{attr_key}"],
                targets=df_sp[f"{attr_key}_id"].to_numpy(dtype=np.int64),
                train_seen_mask=train_seen_masks[attr_key],
                vocab=vocabs[attr_key],
                include_top_confusions=(split_lbl == "val" and attr_key == "product_type"),
            )

    # Part B: Stage 3 -> Stage 3.5 Top-50 Visual Re-ranking on H&M Val & Final Test
    rerank_top_n = int(head_cfg["rerank_top_n"])
    alpha_grid = [float(a) for a in head_cfg["alpha_grid"]]
    val_cache = _prepare_hm_split_top50_cache(df_val, emb_val, val_out, top_n=rerank_top_n)
    test_cache = _prepare_hm_split_top50_cache(df_test, emb_test, test_out, top_n=rerank_top_n)

    metric_only_sweep_val: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        sc = _score_hm_rerank_config(
            val_cache, emb_val, val_out["metric_delta"], alpha=alpha, weights={"vis": 0.0, "metric": 1.0}
        )
        metric_only_sweep_val.append({"alpha": alpha, **sc})

    best_metric_only_val = max(
        metric_only_sweep_val, key=lambda d: d["i2i_precision_at_10_type_colour"]
    )

    attr_only_weights_grid: list[dict[str, float]] = [
        {"vis": 1.0, "metric": 0.0, "product_type": 0.10, "colour": 0.06, "pattern": 0.02, "index_group": 0.01},
        {"vis": 1.0, "metric": 0.0, "product_type": 0.15, "colour": 0.10, "pattern": 0.03, "index_group": 0.01},
        {"vis": 1.0, "metric": 0.0, "product_type": 0.25, "colour": 0.15, "pattern": 0.05, "index_group": 0.02},
        {"vis": 1.0, "metric": 0.0, "product_type": 0.35, "colour": 0.22, "pattern": 0.08, "index_group": 0.03},
    ]
    attr_only_candidates = []
    for w in attr_only_weights_grid:
        sc = _score_hm_rerank_config(val_cache, emb_val, val_out["metric_delta"], alpha=0.0, weights=w)
        attr_only_candidates.append({"weights": w, **sc})
    best_attr_only_val = max(attr_only_candidates, key=lambda d: d["i2i_precision_at_10_type_colour"])

    full_weights_grid: list[dict[str, float]] = [
        {"vis": 0.5, "metric": 0.5, "product_type": 0.15, "colour": 0.10, "pattern": 0.03, "index_group": 0.01},
        {"vis": 0.4, "metric": 0.6, "product_type": 0.20, "colour": 0.12, "pattern": 0.04, "index_group": 0.02},
        {"vis": 0.4, "metric": 0.6, "product_type": 0.30, "colour": 0.18, "pattern": 0.05, "index_group": 0.02},
        {"vis": 0.3, "metric": 0.7, "product_type": 0.35, "colour": 0.22, "pattern": 0.06, "index_group": 0.02},
    ]

    # Part C: Cross-domain Fashionpedia Unfiltered CatConsistency@10 (500 GT crops >= 32x32 px)
    fp_yolo_val_dir = Path(paths["splits"]["hm_product_split"]).parent / "fashionpedia_yolo_val"
    if smoke_test and not fp_yolo_val_dir.exists():
        fp_yolo_val_dir = Path(paths["lakehouse"]["smoke_base_dir"]) / "fashionpedia_yolo_smoke"

    fp_embs, fp_gt_classes = _load_or_extract_fashionpedia_gt_crops(
        fp_val_dir=fp_yolo_val_dir,
        cache_path=out_paths["fp_cache"],
        num_crops=fp_crops,
        seed=seed,
    )
    all_hm_out = _infer_head_outputs_batched(head, emb_all, device=device)
    fp_out = _infer_head_outputs_batched(head, fp_embs, device=device)

    base_fp_cc = _evaluate_fashionpedia_unfiltered_cat_consistency(
        fp_embs=fp_embs,
        fp_gt_classes=fp_gt_classes,
        fp_head_outputs=fp_out,
        hm_df_all=df_all,
        hm_embs_all=emb_all,
        hm_head_outputs_all=all_hm_out,
        alpha=0.0,
        weights={"vis": 1.0, "metric": 0.0},
        top_n=rerank_top_n,
    )

    # Tune (weights, alpha) on Val + OOD Fashionpedia guard curve
    best_full_val_w = max(
        [
            {
                "weights": w,
                **_score_hm_rerank_config(
                    val_cache, emb_val, val_out["metric_delta"], alpha=0.5, weights=w
                ),
            }
            for w in full_weights_grid
        ],
        key=lambda d: d["i2i_precision_at_10_type_colour"],
    )["weights"]

    gate_cfg = head_cfg["gate_cv3"]
    base_val_tc = float(val_cache["baseline_zeroshot"]["i2i_precision_at_10_type_colour"])
    tradeoff_curve: list[dict[str, Any]] = []
    passing_configs: list[dict[str, Any]] = []

    for alpha in alpha_grid:
        hm_sc = _score_hm_rerank_config(
            val_cache, emb_val, val_out["metric_delta"], alpha=alpha, weights=best_full_val_w
        )
        fp_cc = _evaluate_fashionpedia_unfiltered_cat_consistency(
            fp_embs=fp_embs,
            fp_gt_classes=fp_gt_classes,
            fp_head_outputs=fp_out,
            hm_df_all=df_all,
            hm_embs_all=emb_all,
            hm_head_outputs_all=all_hm_out,
            alpha=alpha,
            weights=best_full_val_w,
            top_n=rerank_top_n,
        )
        delta_tc_pp = (hm_sc["i2i_precision_at_10_type_colour"] - base_val_tc) * 100.0
        delta_fp_pp = (fp_cc - base_fp_cc) * 100.0
        gate_res = evaluate_gate_cv3(
            delta_val_i2i_tc_pp=delta_tc_pp,
            delta_fp_cat_consistency_pp=delta_fp_pp,
            attr_metrics_valid=attr_eval["val"]["product_type"]["top1_acc"] > 0.0,
            min_i2i_tc_gain_pp=float(gate_cfg["min_i2i_tc_gain_pp"]),
            max_cat_consistency_drop_pp=float(gate_cfg["max_cat_consistency_drop_pp"]),
        )
        row = {
            "alpha": alpha,
            "val_i2i_type_colour": hm_sc["i2i_precision_at_10_type_colour"],
            "val_i2i_det_class": hm_sc["i2i_precision_at_10_detector_class"],
            "delta_val_i2i_tc_pp": gate_res["delta_val_i2i_tc_pp"],
            "fashionpedia_cat_consistency_10": fp_cc,
            "delta_fp_cat_consistency_pp": gate_res["delta_fp_cat_consistency_pp"],
            "gate_cv3_passed": gate_res["passed"],
            "gate_cv3_decision": gate_res["decision"],
        }
        tradeoff_curve.append(row)
        if gate_res["passed"]:
            passing_configs.append({"alpha": alpha, "weights": best_full_val_w, "gate": gate_res, **row})

    if passing_configs:
        selected_cfg = max(passing_configs, key=lambda d: d["val_i2i_type_colour"])
    else:
        # Honest fallback if no alpha passes both thresholds simultaneously
        selected_row = max(tradeoff_curve, key=lambda d: d["val_i2i_type_colour"])
        selected_cfg = {
            "alpha": selected_row["alpha"],
            "weights": best_full_val_w,
            "gate": evaluate_gate_cv3(
                delta_val_i2i_tc_pp=selected_row["delta_val_i2i_tc_pp"],
                delta_fp_cat_consistency_pp=selected_row["delta_fp_cat_consistency_pp"],
                attr_metrics_valid=attr_eval["val"]["product_type"]["top1_acc"] > 0.0,
                min_i2i_tc_gain_pp=float(gate_cfg["min_i2i_tc_gain_pp"]),
                max_cat_consistency_drop_pp=float(gate_cfg["max_cat_consistency_drop_pp"]),
            ),
            **selected_row,
        }

    chosen_alpha = float(selected_cfg["alpha"])
    chosen_weights = dict(selected_cfg["weights"])

    # Evaluate locked configuration ONCE on Final Test Holdout (7,966 images)
    test_metric_only = _score_hm_rerank_config(
        test_cache, emb_test, test_out["metric_delta"], alpha=best_metric_only_val["alpha"], weights={"vis": 0.0, "metric": 1.0}
    )
    test_attr_only = _score_hm_rerank_config(
        test_cache, emb_test, test_out["metric_delta"], alpha=0.0, weights=best_attr_only_val["weights"]
    )
    test_full_rerank = _score_hm_rerank_config(
        test_cache, emb_test, test_out["metric_delta"], alpha=chosen_alpha, weights=chosen_weights
    )

    _plot_tradeoff_curve(
        curve_rows=tradeoff_curve,
        baseline_fp_cc=base_fp_cc,
        max_drop_pp=float(gate_cfg["max_cat_consistency_drop_pp"]),
        out_fig_path=out_paths["figure"],
    )

    # Save PyTorch checkpoint + export CPU FP32 ONNX + verify parity
    out_paths["pt_model"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "config": {
                "input_dim": int(head_cfg["input_dim"]),
                "hidden_dim": int(head_cfg["hidden_dim"]),
                "dropout": float(head_cfg["dropout"]),
                "input_noise_std": float(head_cfg["input_noise_std"]),
            },
            "vocabs": vocabs,
            "selected_alpha": chosen_alpha,
            "selected_rerank_weights": chosen_weights,
            "train_seen_counts": {
                "product_type": int(np.sum(train_seen_masks["product_type"])),
                "colour": int(np.sum(train_seen_masks["colour"])),
                "pattern": int(np.sum(train_seen_masks["pattern"])),
                "index_group": int(np.sum(train_seen_masks["index_group"])),
            },
        },
        out_paths["pt_model"],
    )

    onnx_path = export_attr_metric_head_to_onnx(
        head=head, output_path=out_paths["onnx_model"], fixed_alpha=chosen_alpha, opset=17
    )
    onnx_verify = verify_attr_metric_head_onnx(
        head=head, onnx_path=onnx_path, fixed_alpha=chosen_alpha, batch_size=51, seed=seed
    )
    from scripts.export_onnx_sidecars import export_attr_metric_head_sidecar

    export_attr_metric_head_sidecar(
        pt_path=out_paths["pt_model"],
        onnx_path=onnx_path,
        meta_path=onnx_path.with_suffix(".meta.json"),
    )

    del head
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "device": str(device),
        "model_params": int(param_count),
        "dataset_counts": {
            "train": len(df_train),
            "val": len(df_val),
            "test": len(df_test),
            "fashionpedia_gt_crops": len(fp_gt_classes),
        },
        "training": {
            "epochs_configured": int(epochs),
            "best_epoch": int(best_epoch),
            "train_elapsed_sec": train_elapsed_sec,
            "peak_vram_mb": train_peak_vram_mb,
            "history": history,
        },
        "part_a_attribute_recognition": attr_eval,
        "part_b_hm_reranking": {
            "val": {
                "baseline_zeroshot": val_cache["baseline_zeroshot"],
                "metric_rerank_only": best_metric_only_val,
                "metric_rerank_alpha_sweep": metric_only_sweep_val,
                "attribute_rerank_only": best_attr_only_val,
                "full_stage35_reranker": {
                    "alpha": chosen_alpha,
                    "weights": chosen_weights,
                    "i2i_precision_at_10_type_colour": selected_cfg["val_i2i_type_colour"],
                    "i2i_precision_at_10_detector_class": selected_cfg["val_i2i_det_class"],
                    "delta_vs_baseline_tc_pp": selected_cfg["delta_val_i2i_tc_pp"],
                },
            },
            "test": {
                "baseline_zeroshot": test_cache["baseline_zeroshot"],
                "metric_rerank_only": {"alpha": best_metric_only_val["alpha"], **test_metric_only},
                "attribute_rerank_only": {"weights": best_attr_only_val["weights"], **test_attr_only},
                "full_stage35_reranker": {
                    "alpha": chosen_alpha,
                    "weights": chosen_weights,
                    **test_full_rerank,
                    "delta_vs_baseline_tc_pp": round(
                        (
                            test_full_rerank["i2i_precision_at_10_type_colour"]
                            - test_cache["baseline_zeroshot"]["i2i_precision_at_10_type_colour"]
                        )
                        * 100.0,
                        4,
                    ),
                },
            },
        },
        "part_c_cross_domain_fashionpedia": {
            "baseline_unfiltered_cat_consistency_10": base_fp_cc,
            "alpha_tradeoff_curve": tradeoff_curve,
            "tradeoff_figure": str(out_paths["figure"]).replace("\\", "/"),
        },
        "gate_cv3_analysis": {
            **selected_cfg["gate"],
            "selected_alpha": chosen_alpha,
            "selected_weights": chosen_weights,
            "status": "READY_FOR_LEAD_DECISION",
        },
        "artifacts": {
            "pt_model": str(out_paths["pt_model"]).replace("\\", "/"),
            "pt_size_mb": round(out_paths["pt_model"].stat().st_size / (1024.0 * 1024.0), 3),
            "onnx_verification": onnx_verify,
        },
    }

    out_paths["report"].parent.mkdir(parents=True, exist_ok=True)
    out_paths["report"].write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[TASK-CV-05B] Report saved to {out_paths['report']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Multi-Task Fashion Attribute & Metric Learning Head.")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--fp-crops", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    train_and_evaluate_attr_metric_head(
        smoke_test=args.smoke_test,
        limit_train=args.limit_train,
        limit_val=args.limit_val,
        epochs=args.epochs,
        fp_crops=args.fp_crops,
        output_override=args.output,
    )


if __name__ == "__main__":
    main()
