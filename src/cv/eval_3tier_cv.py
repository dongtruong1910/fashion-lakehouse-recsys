"""TASK-CV-06: Comprehensive 3-Tier Computer Vision Evaluation (WP-2 Finale).

Evaluates:
- Tier A (In-domain H&M): Consolidates verified Zero-shot (`TASK-CV-02`), Qdrant INT8 (`TASK-CV-03`),
  and Stage 2.5/3.5 Multi-Task Attribute & Metric Head (`TASK-CV-05B`).
- Tier B (Cross-domain Fashionpedia Val, 1,158 images): Sequential VRAM-safe End-to-End evaluation
  comparing `GT Boxes`, `YOLO-World Zero-shot`, and `YOLO11m ONNX FP16` x (`Raw FashionSigLIP`,
  `Unfiltered Stage 3.5`, `Hard-Filtered Stage 3.5`), reporting `Miss Detection Rate`,
  `Conditional CatConsistency@10`, `End-to-End CatConsistency@10`, and 12-class breakdowns.
- Tier C (VN Streetwear): Integrates with `vn_pooled_eval.py` (`AWAITING_VN_PHOTOS` when no images exist).
- Publication figures: `cv_3tier_evaluation.png` and `cv_street_to_shop_qualitative.png`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import torch  # Import torch before any ONNX/YOLO runtime on Windows for CUDA DLL hygiene.

from src.cv.attribute_metric_head import AttrMetricHeadONNXRunner, _l2_normalize_np
from src.cv.detector import GarmentDetector
from src.cv.embedder import MultimodalEmbedder
from src.metrics.cv_metrics import cat_consistency_at_k
from src.utils.config import get_class_mapping_config, get_model_config, get_paths_config
from src.utils.id_utils import normalize_article_id
from src.utils.seed import seed_everything

FASHION_12_CLASSES: tuple[str, ...] = (
    "top",
    "outerwear",
    "pants",
    "shorts",
    "skirt",
    "dress",
    "shoe",
    "bag",
    "hat",
    "eyewear",
    "scarf_tie",
    "belt",
)


def resolve_3tier_eval_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
    fig_override: str | None = None,
    qual_fig_override: str | None = None,
) -> dict[str, Path]:
    """Resolve production vs isolated smoke-test paths for TASK-CV-06 (Finding A03)."""
    prod_report = Path(paths["reports"]["tables_dir"]) / "cv_3tier_evaluation.json"
    prod_fig = Path(paths["reports"]["figures_dir"]) / "cv_3tier_evaluation.png"
    prod_qual_fig = Path(paths["reports"]["figures_dir"]) / "cv_street_to_shop_qualitative.png"

    base_ro = {
        "visual_embeddings": Path(paths["lakehouse"]["gold"]["visual_embeddings"]),
        "item_features_latest": Path(paths["lakehouse"]["gold"]["item_features_latest"]),
        "hm_images_dir": Path(paths["raw"]["images_dir"]),
        "fp_val_dir": Path(paths["splits"]["hm_product_split"]).parent / "fashionpedia_yolo_val",
        "vn_eval_dir": Path(paths["raw"].get("vn_eval_dir", "data/raw/vn_streetwear")),
        "yolo_onnx": Path(paths["models"].get("yolo_onnx", "models/yolo11m_fashion_fp16.onnx")),
        "attr_onnx": Path(paths["models"].get("attr_metric_head_onnx", "models/fashion_attr_metric_head.onnx")),
        "attr_meta": Path(paths["models"].get("attr_metric_head_meta", "models/fashion_attr_metric_head.meta.json")),
        "cv_zs_val": Path(paths["reports"]["tables_dir"]) / "cv_zeroshot_benchmark.json",
        "cv_zs_test": Path(paths["reports"]["tables_dir"]) / "cv_zeroshot_benchmark_test.json",
        "cv_attr_eval": Path(paths["reports"]["tables_dir"]) / "cv_attr_metric_eval.json",
        "qdrant_bench": Path(paths["reports"]["tables_dir"]) / "qdrant_benchmark.json",
        "detector_cmp": Path(paths["reports"]["tables_dir"]) / "detector_comparison.json",
    }

    if not smoke_test:
        return {
            **base_ro,
            "report": Path(output_override) if output_override else prod_report,
            "fig_summary": Path(fig_override) if fig_override else prod_fig,
            "fig_qualitative": Path(qual_fig_override) if qual_fig_override else prod_qual_fig,
        }

    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    writable = {
        "report": Path(output_override) if output_override else (smoke_base / "reports" / "cv_3tier_evaluation_smoke.json"),
        "fig_summary": Path(fig_override) if fig_override else (smoke_base / "figures" / "cv_3tier_evaluation_smoke.png"),
        "fig_qualitative": (
            Path(qual_fig_override)
            if qual_fig_override
            else (smoke_base / "figures" / "cv_street_to_shop_qualitative_smoke.png")
        ),
    }
    protected = {p.resolve() for p in (prod_report, prod_fig, prod_qual_fig)}
    for key_name, target_p in writable.items():
        if target_p.resolve() in protected:
            raise ValueError(
                f"Safety violation (A03): smoke path '{key_name}={target_p}' cannot overwrite production path."
            )
    return {**base_ro, **writable}


def compute_box_iou_xyxy(
    box_a: Sequence[float],
    box_b: Sequence[float],
) -> float:
    """Compute Intersection-over-Union between two `[x1, y1, x2, y2]` boxes safely."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def match_predictions_to_gt_boxes(
    gt_boxes: Sequence[dict[str, Any]],
    pred_boxes: Sequence[dict[str, Any]],
    iou_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Greedy 1-to-1 class-agnostic localization matching sorted by confidence descending."""
    n_gt = len(gt_boxes)
    results: list[dict[str, Any]] = [
        {
            "gt_idx": i,
            "gt_class": str(gt_boxes[i]["gt_class"]),
            "matched": False,
            "best_iou": 0.0,
            "pred_idx": None,
            "pred_class": None,
            "confidence": None,
            "class_match": False,
        }
        for i in range(n_gt)
    ]
    if n_gt == 0 or len(pred_boxes) == 0:
        return results

    pred_order = sorted(
        range(len(pred_boxes)),
        key=lambda idx: (-float(pred_boxes[idx].get("confidence", 0.0)), idx),
    )
    used_gt: set[int] = set()
    for p_idx in pred_order:
        p_box = pred_boxes[p_idx]["bbox_xyxy"]
        best_gt_idx = -1
        best_iou = 0.0
        for g_idx in range(n_gt):
            if g_idx in used_gt:
                continue
            iou = compute_box_iou_xyxy(gt_boxes[g_idx]["bbox_xyxy"], p_box)
            if iou >= float(iou_threshold) and iou > best_iou:
                best_iou = iou
                best_gt_idx = g_idx
        if best_gt_idx >= 0:
            used_gt.add(best_gt_idx)
            p_cls = str(pred_boxes[p_idx]["pred_class"])
            g_cls = str(gt_boxes[best_gt_idx]["gt_class"])
            results[best_gt_idx] = {
                "gt_idx": best_gt_idx,
                "gt_class": g_cls,
                "matched": True,
                "best_iou": round(float(best_iou), 6),
                "pred_idx": int(p_idx),
                "pred_class": p_cls,
                "confidence": round(float(pred_boxes[p_idx].get("confidence", 0.0)), 6),
                "class_match": p_cls == g_cls,
            }
    return results


def aggregate_end_to_end_metrics(
    gt_classes: Sequence[str],
    matched_flags: Sequence[bool],
    per_box_cons_scores: Sequence[float],
    class_match_flags: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compute detection recall, miss rate, conditional & end-to-end CatConsistency@10 + 12-class breakdown."""
    n_gt = len(gt_classes)
    if len(matched_flags) != n_gt or len(per_box_cons_scores) != n_gt:
        raise ValueError("gt_classes, matched_flags, and per_box_cons_scores must have equal length.")

    matched_scores = [float(sc) for m, sc in zip(matched_flags, per_box_cons_scores) if m]
    e2e_scores = [float(sc) if m else 0.0 for m, sc in zip(matched_flags, per_box_cons_scores)]
    n_matched = len(matched_scores)
    recall = n_matched / float(max(1, n_gt))
    cond_cc = float(np.mean(matched_scores)) if n_matched > 0 else 0.0
    e2e_cc = float(np.mean(e2e_scores)) if n_gt > 0 else 0.0

    per_class: dict[str, dict[str, Any]] = {}
    for cls_name in FASHION_12_CLASSES:
        idxs = [i for i, c in enumerate(gt_classes) if str(c) == cls_name]
        c_gt = len(idxs)
        c_matched = [i for i in idxs if matched_flags[i]]
        c_n_m = len(c_matched)
        c_rec = c_n_m / float(max(1, c_gt)) if c_gt > 0 else 0.0
        c_cond = float(np.mean([per_box_cons_scores[i] for i in c_matched])) if c_n_m > 0 else 0.0
        c_e2e = float(np.mean([per_box_cons_scores[i] if matched_flags[i] else 0.0 for i in idxs])) if c_gt > 0 else 0.0
        per_class[cls_name] = {
            "num_gt_boxes": c_gt,
            "num_matched_boxes": c_n_m,
            "gt_box_recall_at_iou50": round(c_rec, 6),
            "miss_detection_rate": round(1.0 - c_rec, 6) if c_gt > 0 else 0.0,
            "conditional_cat_consistency_at_10": round(c_cond, 6),
            "end_to_end_cat_consistency_at_10": round(c_e2e, 6),
        }

    out: dict[str, Any] = {
        "num_gt_boxes": n_gt,
        "num_matched_boxes": n_matched,
        "gt_box_recall_at_iou50": round(recall, 6),
        "miss_detection_rate": round(1.0 - recall, 6),
        "conditional_cat_consistency_at_10": round(cond_cc, 6),
        "end_to_end_cat_consistency_at_10": round(e2e_cc, 6),
        "per_class": per_class,
    }
    if class_match_flags is not None:
        if len(class_match_flags) != n_gt:
            raise ValueError("class_match_flags length mismatch.")
        n_cls_ok = sum(1 for m, ok in zip(matched_flags, class_match_flags) if m and ok)
        out["pred_class_accuracy_on_matched"] = round(n_cls_ok / float(max(1, n_matched)), 6)
    return out


def load_hm_catalog_for_eval(
    vis_parquet_path: Path,
    item_features_path: Path,
    runner: AttrMetricHeadONNXRunner,
) -> dict[str, Any]:
    """Load 105,099 H&M visual embeddings + 17-col item metadata + precompute Stage 2.5/3.5 refined embeddings."""
    df_emb = pd.read_parquet(vis_parquet_path, columns=["article_id", "visual_emb"])
    df_emb["article_id"] = [normalize_article_id(x) for x in df_emb["article_id"].astype(str).tolist()]

    df_meta = pd.read_parquet(
        item_features_path,
        columns=[
            "article_id",
            "prod_name",
            "product_type_name",
            "colour_group_name",
            "graphical_appearance_name",
            "index_group_name",
            "detector_class",
            "image_rel_path",
        ],
    )
    df_meta["article_id"] = [normalize_article_id(x) for x in df_meta["article_id"].astype(str).tolist()]

    df = (
        df_emb.merge(df_meta, on="article_id", how="inner")
        .sort_values("article_id", kind="mergesort")
        .reset_index(drop=True)
    )
    hm_embs = _l2_normalize_np(np.stack(df["visual_emb"].to_numpy()).astype(np.float32))
    df = df.drop(columns=["visual_emb"])

    head_out = runner.predict_batch(hm_embs, batch_size=2048)
    hm_refined_embs = head_out["refined_emb"]

    attr_col_map = {
        "product_type": "product_type_name",
        "colour": "colour_group_name",
        "pattern": "graphical_appearance_name",
        "index_group": "index_group_name",
    }
    hm_attr_indices: dict[str, np.ndarray] = {}
    for attr_k, col_name in attr_col_map.items():
        l2i = runner.label_to_idx.get(attr_k, {})
        hm_attr_indices[attr_k] = (
            df[col_name].fillna("").astype(str).map(l2i).fillna(-1).to_numpy(dtype=np.int64)
        )

    hm_det_classes = df["detector_class"].fillna("other").astype(str).to_numpy()
    class_to_indices: dict[str, np.ndarray] = {
        cls_name: np.flatnonzero(hm_det_classes == cls_name) for cls_name in FASHION_12_CLASSES
    }

    return {
        "df": df,
        "article_ids": df["article_id"].astype(str).to_numpy(),
        "prod_names": df["prod_name"].astype(str).to_numpy(),
        "product_type_names": df["product_type_name"].astype(str).to_numpy(),
        "colour_group_names": df["colour_group_name"].astype(str).to_numpy(),
        "detector_classes": hm_det_classes,
        "image_rel_paths": df["image_rel_path"].astype(str).to_numpy(),
        "hm_embs": hm_embs,
        "hm_refined_embs": hm_refined_embs,
        "hm_attr_indices": hm_attr_indices,
        "class_to_indices": class_to_indices,
    }


def retrieve_top_k_hm(
    query_embs: np.ndarray,
    query_refined_embs: np.ndarray,
    query_probs: dict[str, np.ndarray],
    catalog: dict[str, Any],
    runner: AttrMetricHeadONNXRunner,
    use_stage35: bool = False,
    filter_classes: Sequence[str | None] | None = None,
    top_n: int = 50,
    k_eval: int = 10,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Retrieve Top-K H&M catalog indices and scores (Unfiltered or Hard-Filtered + Stage 3.5)."""
    n_q = int(query_embs.shape[0])
    if n_q == 0:
        return np.empty((0, k_eval), dtype=np.int64), np.empty((0, k_eval), dtype=np.float32)

    hm_embs = catalog["hm_embs"]
    hm_ref = catalog["hm_refined_embs"]
    hm_attr_ids = catalog["hm_attr_indices"]
    class_to_indices = catalog["class_to_indices"]
    n_cat = int(hm_embs.shape[0])
    eff_top_n = min(int(top_n if use_stage35 else k_eval), n_cat)

    use_gpu = torch.cuda.is_available()
    dev = torch.device("cuda" if use_gpu else "cpu")
    hm_t = torch.from_numpy(hm_embs).to(device=dev, dtype=torch.float32)

    top_n_idx = np.zeros((n_q, eff_top_n), dtype=np.int64)
    top_n_vis = np.zeros((n_q, eff_top_n), dtype=np.float32)

    with torch.no_grad():
        if filter_classes is None:
            for start in range(0, n_q, chunk_size):
                end = min(start + chunk_size, n_q)
                qb = torch.from_numpy(query_embs[start:end]).to(device=dev, dtype=torch.float32)
                sims = qb @ hm_t.T
                vals, idxs = torch.topk(sims, k=eff_top_n, dim=1)
                top_n_idx[start:end] = idxs.cpu().numpy()
                top_n_vis[start:end] = vals.cpu().numpy()
        else:
            grouped: dict[str, list[int]] = {}
            for qi, fc in enumerate(filter_classes):
                key = str(fc) if (fc is not None and len(class_to_indices.get(str(fc), ())) > 0) else "__ALL__"
                grouped.setdefault(key, []).append(qi)

            for key, q_indices in grouped.items():
                pool_np = np.arange(n_cat, dtype=np.int64) if key == "__ALL__" else class_to_indices[key]
                pool_t = torch.from_numpy(pool_np).to(device=dev, dtype=torch.long)
                hm_sub = hm_t[pool_t]
                k_local = min(eff_top_n, len(pool_np))
                for start in range(0, len(q_indices), chunk_size):
                    sub_qi = q_indices[start : start + chunk_size]
                    qb = torch.from_numpy(query_embs[sub_qi]).to(device=dev, dtype=torch.float32)
                    sims = qb @ hm_sub.T
                    vals, local_pos = torch.topk(sims, k=k_local, dim=1)
                    global_pos = pool_np[local_pos.cpu().numpy()]
                    vals_np = vals.cpu().numpy()
                    if k_local < eff_top_n:
                        pad = eff_top_n - k_local
                        global_pos = np.pad(global_pos, ((0, 0), (0, pad)), mode="edge")
                        vals_np = np.pad(vals_np, ((0, 0), (0, pad)), mode="edge")
                    top_n_idx[sub_qi] = global_pos
                    top_n_vis[sub_qi] = vals_np

    del hm_t
    if use_gpu:
        torch.cuda.empty_cache()

    if not use_stage35:
        return top_n_idx[:, :k_eval], top_n_vis[:, :k_eval]

    weights = runner.selected_rerank_weights
    scores = float(weights.get("vis", 1.0)) * top_n_vis
    w_metric = float(weights.get("metric", 0.0))
    if w_metric != 0.0:
        metric_sims = np.einsum("nd,nkd->nk", query_refined_embs, hm_ref[top_n_idx])
        scores = scores + w_metric * metric_sims

    for attr_k, prob_k in (
        ("product_type", "probs_product_type"),
        ("colour", "probs_colour"),
        ("pattern", "probs_pattern"),
        ("index_group", "probs_index_group"),
    ):
        w_a = float(weights.get(attr_k, 0.0))
        if w_a != 0.0 and prob_k in query_probs and attr_k in hm_attr_ids:
            cand_ids = hm_attr_ids[attr_k][top_n_idx]
            valid = (cand_ids >= 0) & (cand_ids < query_probs[prob_k].shape[1])
            safe_ids = np.clip(cand_ids, 0, max(0, query_probs[prob_k].shape[1] - 1))
            matched_probs = np.where(valid, np.take_along_axis(query_probs[prob_k], safe_ids, axis=1), 0.0)
            scores = scores + w_a * matched_probs.astype(np.float32)

    local_order = np.argsort(-scores, axis=1, kind="mergesort")[:, :k_eval]
    final_idx = np.take_along_axis(top_n_idx, local_order, axis=1)
    final_scores = np.take_along_axis(scores, local_order, axis=1)
    return final_idx, final_scores


def _load_fashionpedia_val_records(
    fp_val_dir: Path,
    id_to_class: dict[int, str],
    min_box_px: int = 32,
    max_images: int | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    img_dir = fp_val_dir / "images" / "val"
    lbl_dir = fp_val_dir / "labels" / "val"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"Fashionpedia val images/labels missing in '{fp_val_dir}'.")

    lbl_files = sorted(lbl_dir.glob("*.txt"))
    if max_images is not None:
        lbl_files = lbl_files[: int(max_images)]

    records: list[dict[str, Any]] = []
    total_raw_boxes = 0
    total_valid_boxes = 0

    for lbl_file in lbl_files:
        img_file = img_dir / f"{lbl_file.stem}.jpg"
        if not img_file.exists():
            continue
        with Image.open(img_file) as im:
            w, h = im.size
        lines = [ln.strip() for ln in lbl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        valid_gt: list[dict[str, Any]] = []
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            if cls_id not in id_to_class:
                continue
            total_raw_boxes += 1
            cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            x1 = float(max(0, min(w - 1, int(round((cx - bw / 2.0) * w)))))
            y1 = float(max(0, min(h - 1, int(round((cy - bh / 2.0) * h)))))
            x2 = float(max(0, min(w, int(round((cx + bw / 2.0) * w)))))
            y2 = float(max(0, min(h, int(round((cy + bh / 2.0) * h)))))
            if (x2 - x1) >= min_box_px and (y2 - y1) >= min_box_px:
                total_valid_boxes += 1
                valid_gt.append({"bbox_xyxy": (x1, y1, x2, y2), "gt_class": id_to_class[cls_id]})

        records.append(
            {
                "image_path": img_file,
                "image_stem": lbl_file.stem,
                "width": w,
                "height": h,
                "gt_boxes": valid_gt,
            }
        )
    return records, total_raw_boxes, total_valid_boxes


def _run_detector_on_records(
    weights_path: Path | str,
    records: Sequence[dict[str, Any]],
    conf_threshold: float,
    iou_threshold: float,
) -> tuple[list[list[dict[str, Any]]], float]:
    detector = GarmentDetector(weights_path=weights_path, device="cuda")
    detector.load()
    t0 = time.perf_counter()
    all_preds: list[list[dict[str, Any]]] = []
    for rec in records:
        with Image.open(rec["image_path"]) as im:
            rgb = im.convert("RGB")
            dets = detector.detect(rgb, conf_threshold=conf_threshold, iou_threshold=iou_threshold)
        all_preds.append(
            [
                {
                    "bbox_xyxy": tuple(float(v) for v in d.bbox_xyxy),
                    "pred_class": str(d.detector_class),
                    "confidence": float(d.confidence),
                }
                for d in dets
            ]
        )
    elapsed = round(time.perf_counter() - t0, 3)
    detector.unload()
    return all_preds, elapsed


def _encode_unique_crops(
    crop_keys: list[tuple[int, tuple[int, int, int, int]]],
    records: Sequence[dict[str, Any]],
    batch_size: int = 128,
) -> tuple[dict[tuple[int, tuple[int, int, int, int]], int], np.ndarray]:
    unique_keys: list[tuple[int, tuple[int, int, int, int]]] = []
    key_to_idx: dict[tuple[int, tuple[int, int, int, int]], int] = {}
    for k in crop_keys:
        if k not in key_to_idx:
            key_to_idx[k] = len(unique_keys)
            unique_keys.append(k)

    by_img: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = {}
    for idx, (img_i, box_i) in enumerate(unique_keys):
        by_img.setdefault(img_i, []).append((idx, box_i))

    ordered_crops: list[Image.Image | None] = [None] * len(unique_keys)
    for img_i, items in by_img.items():
        with Image.open(records[img_i]["image_path"]) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            for out_idx, (x1, y1, x2, y2) in items:
                cx1 = max(0, min(w - 1, x1))
                cy1 = max(0, min(h - 1, y1))
                cx2 = max(cx1 + 1, min(w, x2))
                cy2 = max(cy1 + 1, min(h, y2))
                ordered_crops[out_idx] = rgb.crop((cx1, cy1, cx2, cy2))

    pil_list = [c for c in ordered_crops if c is not None]
    embedder = MultimodalEmbedder(candidate_key="fashion_siglip", device="cuda")
    embedder.load()
    vecs: list[np.ndarray] = []
    for start in range(0, len(pil_list), int(batch_size)):
        vecs.append(embedder.encode_images(pil_list[start : start + int(batch_size)]))
    embedder.unload()

    embs = _l2_normalize_np(np.vstack(vecs)) if vecs else np.empty((0, 768), dtype=np.float32)
    return key_to_idx, embs


def _score_retrieved_consistency(
    gt_classes: Sequence[str],
    top_idx: np.ndarray,
    hm_ptype_names: np.ndarray,
    det_to_hm: dict[str, set[str]],
) -> list[float]:
    return [
        float(
            cat_consistency_at_k(
                retrieved_product_types=hm_ptype_names[top_idx[i]].tolist(),
                allowed_product_types=det_to_hm[str(gt_classes[i])],
                k=10,
            )
        )
        for i in range(len(gt_classes))
    ]


def _plot_3tier_summary(
    detector_cmp: dict[str, Any],
    tier_b: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot 2-panel DPI 200 summary: Panel A (12-class AP@50) & Panel B (CatConsistency@10 + Miss Rate)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.2), dpi=200)

    # Panel A: 12-class AP@50 sorted by delta descending
    cmp_sum = detector_cmp.get("comparison_summary", {})
    top_cls_rows = cmp_sum.get("top_improved_classes", [])
    if top_cls_rows:
        classes_sorted = [str(r["class_name"]) for r in top_cls_rows]
        zs_vals = [float(r["zeroshot_ap50"]) for r in top_cls_rows]
        y11_vals = [float(r["finetuned_onnx_ap50"]) for r in top_cls_rows]
    else:
        zs_map = detector_cmp.get("zeroshot_per_class", {})
        y11_map = detector_cmp.get("finetuned_onnx_eval", {}).get("per_class_ap50", {})
        classes_sorted = list(FASHION_12_CLASSES)
        zs_vals = [float(zs_map.get(c, 0.0)) for c in classes_sorted]
        y11_vals = [float(y11_map.get(c, 0.0)) for c in classes_sorted]

    y = np.arange(len(classes_sorted))[::-1]
    h = 0.36
    b_zs = ax1.barh(y - h / 2, zs_vals, h, label="YOLO-World (Zero-shot)", color="#9E9E9E")
    b_y11 = ax1.barh(y + h / 2, y11_vals, h, label="YOLO11m (ONNX FP16)", color="#2E7D32")
    ax1.set_yticks(y)
    ax1.set_yticklabels(classes_sorted, fontsize=9.2)
    ax1.set_xlim(0.0, 1.13)
    ax1.set_xlabel("AP@50 on Fashionpedia Val (1,158 images)", fontsize=10)
    ax1.set_title("Panel A: Per-Class AP@50 (YOLO-World vs YOLO11m ONNX FP16)", fontsize=11.2, pad=28)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.8, frameon=True)
    for bar, v in zip(b_zs, zs_vals):
        ax1.text(v + 0.012, bar.get_y() + bar.get_height() / 2.0, f"{v:.3f}", va="center", ha="left", fontsize=7.4, color="#555555")
    for bar, v in zip(b_y11, y11_vals):
        ax1.text(v + 0.012, bar.get_y() + bar.get_height() / 2.0, f"{v:.3f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#1B5E20")

    # Panel B: End-to-End vs Conditional CatConsistency@10
    yw = tier_b["yolo_world_zeroshot"]
    y11 = tier_b["yolo11m_onnx_fp16"]
    gt_ub = float(tier_b["gt_box_upper_bound"]["unfiltered_stage35"]["conditional_cat_consistency_at_10"])

    cfgs = [
        ("YW\nRaw", yw["unfiltered_raw_siglip"]),
        ("YW\n+S3.5", yw["unfiltered_stage35"]),
        ("Y11m\nRaw", y11["unfiltered_raw_siglip"]),
        ("Y11m\n+S3.5", y11["unfiltered_stage35"]),
        ("YW\nFilt+S3.5", yw["filtered_stage35"]),
        ("Y11m\nFilt+S3.5", y11["filtered_stage35"]),
    ]
    x_labels = [c[0] for c in cfgs]
    e2e_vals = [float(c[1]["end_to_end_cat_consistency_at_10"]) * 100.0 for c in cfgs]
    cond_vals = [float(c[1]["conditional_cat_consistency_at_10"]) * 100.0 for c in cfgs]

    x = np.arange(len(x_labels))
    w = 0.36
    bars_e2e = ax2.bar(x - w / 2, e2e_vals, w, label="End-to-End CatCons@10 (Miss=0)", color="#1976D2")
    bars_cond = ax2.bar(x + w / 2, cond_vals, w, label="Conditional CatCons@10 (Matched)", color="#F57C00")
    ax2.axhline(
        gt_ub * 100.0,
        linestyle="--",
        linewidth=1.5,
        color="#6A1B9A",
        label=f"GT-Box Upper Bound S3.5 ({gt_ub * 100.0:.1f}%)",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.8)
    ax2.set_ylim(0.0, 126.0)
    ax2.set_ylabel("CatConsistency@10 (%)", fontsize=10)
    ax2.set_title("Panel B: Tier B Cross-Domain CatConsistency@10 & Miss Rate", fontsize=11.2, pad=28)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    for bar, v in zip(bars_e2e, e2e_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3)
    for bar, v in zip(bars_cond, cond_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3)

    yw_miss = float(yw["miss_detection_rate"]) * 100.0
    y11_miss = float(y11["miss_detection_rate"]) * 100.0
    ax2.text(
        0.98,
        0.97,
        f"Miss Detection Rate (IoU@0.5):\nYOLO-World: {yw_miss:.1f}%  |  YOLO11m ONNX: {y11_miss:.1f}%",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFDE7", "edgecolor": "#FBC02D", "alpha": 0.94},
    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _select_qualitative_cases(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Deterministically select 3 diverse success cases (>=0.9 CatCons, IoU>=0.7) + 1 honest failure case."""
    if not candidates:
        return []

    success_pool = [
        c for c in candidates if c["cat_cons_10"] >= 0.9 and c["iou"] >= 0.7 and c["class_match"]
    ]
    chosen: list[dict[str, Any]] = []
    used_imgs: set[int] = set()
    preferred_groups = [
        ("top",),
        ("dress", "outerwear"),
        ("pants", "bag", "shoe"),
    ]
    for grp in preferred_groups:
        match = next(
            (
                c
                for c in success_pool
                if c["gt_class"] in grp and c["img_idx"] not in used_imgs
            ),
            None,
        )
        if match is not None:
            chosen.append(match)
            used_imgs.add(match["img_idx"])

    for c in sorted(success_pool, key=lambda d: (-d["cat_cons_10"], -d["iou"], d["img_idx"])):
        if len(chosen) >= 3:
            break
        if c["img_idx"] not in used_imgs:
            chosen.append(c)
            used_imgs.add(c["img_idx"])

    while len(chosen) < min(3, len(candidates)):
        rem = [c for c in sorted(candidates, key=lambda d: (-d["cat_cons_10"], -d["iou"], d["img_idx"])) if c["img_idx"] not in used_imgs]
        if not rem:
            break
        chosen.append(rem[0])
        used_imgs.add(rem[0]["img_idx"])

    failure_pool = [
        c
        for c in candidates
        if c["cat_cons_10"] <= 0.5 and c["img_idx"] not in used_imgs
    ]
    failure_pool.sort(
        key=lambda d: (
            0 if d["gt_class"] in ("scarf_tie", "belt") else 1,
            d["cat_cons_10"],
            d["img_idx"],
        )
    )
    if failure_pool:
        chosen.append({**failure_pool[0], "is_failure": True})
    else:
        rem = [c for c in sorted(candidates, key=lambda d: (d["cat_cons_10"], d["img_idx"])) if c["img_idx"] not in used_imgs]
        if rem:
            chosen.append({**rem[0], "is_failure": True})
        elif candidates:
            chosen.append({**candidates[-1], "is_failure": True})
    return chosen[:4]


def _plot_qualitative_grid(
    selected_cases: list[dict[str, Any]],
    records: Sequence[dict[str, Any]],
    catalog: dict[str, Any],
    hm_images_dir: Path,
    det_to_hm: dict[str, set[str]],
    out_path: Path,
) -> None:
    """Render 4x7 Street-to-Shop qualitative figure (Query BBox | Crop+4Attrs | Top-5 H&M items)."""
    n_rows = max(1, len(selected_cases))
    fig, axes = plt.subplots(n_rows, 7, figsize=(15.5, 2.75 * n_rows), dpi=200)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    aids = catalog["article_ids"]
    ptypes = catalog["product_type_names"]
    colours = catalog["colour_group_names"]
    rel_paths = catalog["image_rel_paths"]

    for r_i, case in enumerate(selected_cases):
        rec = records[case["img_idx"]]
        with Image.open(rec["image_path"]) as im:
            rgb = im.convert("RGB")

        # Col 0: Full image + YOLO11m ONNX bbox
        ax0 = axes[r_i, 0]
        ax0.imshow(rgb)
        x1, y1, x2, y2 = case["pred_box"]
        box_color = "#D32F2F" if case.get("is_failure") else "#00C853"
        rect = patches.Rectangle(
            (x1, y1), max(1.0, x2 - x1), max(1.0, y2 - y1),
            linewidth=2.0, edgecolor=box_color, facecolor="none",
        )
        ax0.add_patch(rect)
        tag = "FAIL" if case.get("is_failure") else "PASS"
        ax0.set_title(
            f"[{tag}] GT:{case['gt_class']}\nY11m:{case['pred_class']} ({case['conf']:.2f})",
            fontsize=7.8,
            color="#B71C1C" if case.get("is_failure") else "#1B5E20",
        )
        ax0.axis("off")

        # Col 1: Cropped garment + Stage 2.5 predicted attributes
        ax1 = axes[r_i, 1]
        crop_im = GarmentDetector.crop_box(rgb, case["pred_box"])
        ax1.imshow(crop_im)
        attrs = case["pred_attrs"]
        ax1.set_title(
            f"{attrs.product_type.label} ({attrs.product_type.confidence:.2f})\n"
            f"{attrs.colour.label} | {attrs.pattern.label}\n{attrs.index_group.label}",
            fontsize=7.0,
        )
        ax1.axis("off")

        # Col 2..6: Top-5 H&M catalog matches
        allowed_set = det_to_hm.get(case["gt_class"], set())
        for rank_j in range(5):
            ax_k = axes[r_i, 2 + rank_j]
            if rank_j < len(case["top5_idx"]):
                cat_i = int(case["top5_idx"][rank_j])
                sc = float(case["top5_scores"][rank_j])
                hm_pt = str(ptypes[cat_i])
                hm_col = str(colours[cat_i])
                hm_img_p = hm_images_dir / str(rel_paths[cat_i])
                if hm_img_p.exists():
                    with Image.open(hm_img_p) as him:
                        ax_k.imshow(him.convert("RGB"))
                else:
                    ax_k.text(0.5, 0.5, str(aids[cat_i]), ha="center", va="center", fontsize=7)
                is_hit = hm_pt in allowed_set
                b_col = "#2E7D32" if is_hit else "#D32F2F"
                for spine in ax_k.spines.values():
                    spine.set_edgecolor(b_col)
                    spine.set_linewidth(2.5)
                ax_k.set_xticks([])
                ax_k.set_yticks([])
                ax_k.set_title(f"{hm_pt[:13]}\n{hm_col[:10]} ({sc:.2f})", fontsize=6.9, color=b_col)
            else:
                ax_k.axis("off")

    fig.suptitle(
        "Stage 1 (YOLO11m ONNX) -> Stage 2.5 (4 Attributes) -> Stage 3.5 Top-5 Street-to-Shop Retrieval",
        fontsize=11.5,
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_3tier_cv_evaluation(
    smoke_test: bool = False,
    max_images: int | None = None,
    output_override: str | None = None,
    fig_override: str | None = None,
    qual_fig_override: str | None = None,
) -> dict[str, Any]:
    """Execute TASK-CV-06 3-tier evaluation pipeline sequentially within 8GB VRAM."""
    t_start = time.perf_counter()
    paths = get_paths_config()
    model_cfg = get_model_config()
    class_cfg = get_class_mapping_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    if smoke_test and max_images is None:
        max_images = 30

    io_paths = resolve_3tier_eval_paths(
        paths=paths,
        smoke_test=smoke_test,
        output_override=output_override,
        fig_override=fig_override,
        qual_fig_override=qual_fig_override,
    )
    det_cfg = model_cfg["cv"]["detector"]
    conf_th = float(det_cfg.get("conf_threshold", 0.28))
    iou_th = float(det_cfg.get("iou_threshold", 0.45))

    id_to_class = {int(k): str(v) for k, v in class_cfg["detector_classes"].items()}
    det_to_hm = {str(k): set(v) for k, v in class_cfg["detector_to_hm_product_types"].items()}

    # Tier A summary from verified JSON reports
    zs_val = json.loads(io_paths["cv_zs_val"].read_text(encoding="utf-8"))
    zs_test = json.loads(io_paths["cv_zs_test"].read_text(encoding="utf-8"))
    attr_eval = json.loads(io_paths["cv_attr_eval"].read_text(encoding="utf-8"))
    qd_bench = json.loads(io_paths["qdrant_bench"].read_text(encoding="utf-8"))
    det_cmp = json.loads(io_paths["detector_cmp"].read_text(encoding="utf-8"))

    tier_a = {
        "zeroshot_val_best": {
            "model_key": zs_val.get("best_model_key"),
            "num_images": zs_val.get("num_images"),
            "metrics": zs_val.get("models", {}).get(zs_val.get("best_model_key", "fashion_siglip")),
        },
        "zeroshot_test_holdout": {
            "num_images": zs_test.get("num_images"),
            "metrics": zs_test.get("models", {}).get("fashion_siglip"),
        },
        "attribute_metric_head": {
            "attribute_recognition": attr_eval.get("part_a_attribute_recognition"),
            "hm_reranking": attr_eval.get("part_b_hm_reranking"),
            "gate_cv3": attr_eval.get("gate_cv3_analysis"),
        },
        "qdrant_int8_quantization": {
            "points_count": qd_bench.get("points_count"),
            "hnsw_int8_rescore_2x": qd_bench.get("search_benchmarks", {}).get("hnsw_int8_rescore_2x"),
        },
    }

    # Tier B: Sequential phases on Fashionpedia Val
    records, raw_gt_boxes, valid_gt_boxes = _load_fashionpedia_val_records(
        io_paths["fp_val_dir"], id_to_class=id_to_class, min_box_px=32, max_images=max_images
    )
    print(
        f"[TASK-CV-06] Fashionpedia Val loaded: {len(records)} images, "
        f"{raw_gt_boxes} raw GT boxes -> {valid_gt_boxes} valid GT boxes (>=32px)"
    )

    # Phase 1: YOLO-World Zero-shot
    yw_local = Path("models") / str(det_cfg["zeroshot_model"])
    yw_weights = str(yw_local if yw_local.exists() else det_cfg["zeroshot_model"])
    yw_preds, yw_sec = _run_detector_on_records(
        weights_path=yw_weights,
        records=records,
        conf_threshold=conf_th,
        iou_threshold=iou_th,
    )
    print(f"[TASK-CV-06] Phase 1 YOLO-World finished in {yw_sec}s")

    # Phase 2: YOLO11m ONNX FP16
    y11_preds, y11_sec = _run_detector_on_records(
        weights_path=io_paths["yolo_onnx"],
        records=records,
        conf_threshold=conf_th,
        iou_threshold=iou_th,
    )
    print(f"[TASK-CV-06] Phase 2 YOLO11m ONNX FP16 finished in {y11_sec}s")

    # Match predictions 1-to-1 against GT boxes (IoU >= 0.50)
    yw_matches_per_img = [
        match_predictions_to_gt_boxes(rec["gt_boxes"], preds, iou_threshold=0.50)
        for rec, preds in zip(records, yw_preds)
    ]
    y11_matches_per_img = [
        match_predictions_to_gt_boxes(rec["gt_boxes"], preds, iou_threshold=0.50)
        for rec, preds in zip(records, y11_preds)
    ]

    # Phase 3: Collect unique crops (GT + matched YW + matched Y11m) and encode with FashionSigLIP
    def _quant_box(box: Sequence[float]) -> tuple[int, int, int, int]:
        return (int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3])))

    gt_flat: list[dict[str, Any]] = []
    yw_flat: list[dict[str, Any]] = []
    y11_flat: list[dict[str, Any]] = []
    all_crop_keys: list[tuple[int, tuple[int, int, int, int]]] = []

    for img_i, rec in enumerate(records):
        for g_i, g_box in enumerate(rec["gt_boxes"]):
            gt_key = (img_i, _quant_box(g_box["bbox_xyxy"]))
            all_crop_keys.append(gt_key)
            gt_flat.append({"img_idx": img_i, "gt_class": g_box["gt_class"], "crop_key": gt_key})

            yw_m = yw_matches_per_img[img_i][g_i]
            yw_key = (
                (img_i, _quant_box(yw_preds[img_i][yw_m["pred_idx"]]["bbox_xyxy"]))
                if yw_m["matched"] and yw_m["pred_idx"] is not None
                else None
            )
            if yw_key is not None:
                all_crop_keys.append(yw_key)
            yw_flat.append({**yw_m, "img_idx": img_i, "crop_key": yw_key})

            y11_m = y11_matches_per_img[img_i][g_i]
            y11_pred_box = (
                y11_preds[img_i][y11_m["pred_idx"]]["bbox_xyxy"]
                if y11_m["matched"] and y11_m["pred_idx"] is not None
                else None
            )
            y11_key = (img_i, _quant_box(y11_pred_box)) if y11_pred_box is not None else None
            if y11_key is not None:
                all_crop_keys.append(y11_key)
            y11_flat.append({**y11_m, "img_idx": img_i, "crop_key": y11_key, "pred_box": y11_pred_box})

    t_enc0 = time.perf_counter()
    crop_key_to_idx, unique_crop_embs = _encode_unique_crops(all_crop_keys, records=records, batch_size=128)
    enc_sec = round(time.perf_counter() - t_enc0, 3)
    print(f"[TASK-CV-06] Phase 3 Encoded {len(unique_crop_embs)} unique crops in {enc_sec}s")

    # Phase 4: AttrMetricHeadONNXRunner (CPU) for H&M catalog & Fashionpedia crops
    runner = AttrMetricHeadONNXRunner(onnx_path=io_paths["attr_onnx"], meta_path=io_paths["attr_meta"])
    runner.load()
    catalog = load_hm_catalog_for_eval(
        vis_parquet_path=io_paths["visual_embeddings"],
        item_features_path=io_paths["item_features_latest"],
        runner=runner,
    )
    crop_head_out = runner.predict_batch(unique_crop_embs, batch_size=2048)

    def _eval_detector_stream(
        flat_items: list[dict[str, Any]],
        is_gt: bool = False,
    ) -> dict[str, Any]:
        gt_classes = [it["gt_class"] for it in flat_items]
        matched_flags = [True if is_gt else bool(it["matched"]) for it in flat_items]
        class_match_flags = [True if is_gt else bool(it["class_match"]) for it in flat_items]

        active_pos = [i for i, m in enumerate(matched_flags) if m]
        active_crop_idx = [crop_key_to_idx[flat_items[i]["crop_key"]] for i in active_pos]

        q_emb = unique_crop_embs[active_crop_idx]
        q_ref = crop_head_out["refined_emb"][active_crop_idx]
        q_probs = {k: v[active_crop_idx] for k, v in crop_head_out.items() if k.startswith("probs_")}
        active_gt_cls = [gt_classes[i] for i in active_pos]
        active_filter_cls = [
            gt_classes[i] if is_gt else flat_items[i]["pred_class"] for i in active_pos
        ]

        hm_ptype_names = catalog["product_type_names"]
        stream_out: dict[str, Any] = {}
        top_idx_filt_s35 = None
        top_sc_filt_s35 = None
        scores_filt_s35 = None

        for mode_name, use_s35, filt_cls in (
            ("unfiltered_raw_siglip", False, None),
            ("unfiltered_stage35", True, None),
            ("filtered_stage35", True, active_filter_cls),
        ):
            top_idx, top_sc = retrieve_top_k_hm(
                query_embs=q_emb,
                query_refined_embs=q_ref,
                query_probs=q_probs,
                catalog=catalog,
                runner=runner,
                use_stage35=use_s35,
                filter_classes=filt_cls,
                top_n=50,
                k_eval=10,
            )
            active_cons = _score_retrieved_consistency(active_gt_cls, top_idx, hm_ptype_names, det_to_hm)
            full_cons = [0.0] * len(flat_items)
            for pos_local, orig_i in enumerate(active_pos):
                full_cons[orig_i] = active_cons[pos_local]
            stream_out[mode_name] = aggregate_end_to_end_metrics(
                gt_classes=gt_classes,
                matched_flags=matched_flags,
                per_box_cons_scores=full_cons,
                class_match_flags=None if is_gt else class_match_flags,
            )
            if mode_name == "filtered_stage35":
                top_idx_filt_s35 = top_idx
                top_sc_filt_s35 = top_sc
                scores_filt_s35 = active_cons

        if not is_gt:
            n_gt = len(flat_items)
            n_m = sum(1 for m in matched_flags if m)
            n_cm = sum(1 for m, ok in zip(matched_flags, class_match_flags) if m and ok)
            stream_out["num_gt_boxes"] = n_gt
            stream_out["num_matched_boxes"] = n_m
            stream_out["gt_box_recall_at_iou50"] = round(n_m / float(max(1, n_gt)), 6)
            stream_out["miss_detection_rate"] = round(1.0 - (n_m / float(max(1, n_gt))), 6)
            stream_out["pred_class_accuracy_on_matched"] = round(n_cm / float(max(1, n_m)), 6)
        else:
            stream_out["_active_extra"] = (active_pos, top_idx_filt_s35, top_sc_filt_s35, scores_filt_s35)
        if not is_gt:
            stream_out["_active_extra"] = (active_pos, top_idx_filt_s35, top_sc_filt_s35, scores_filt_s35)
        return stream_out

    gt_eval = _eval_detector_stream(gt_flat, is_gt=True)
    gt_eval.pop("_active_extra", None)
    yw_eval = _eval_detector_stream(yw_flat, is_gt=False)
    yw_eval.pop("_active_extra", None)
    y11_eval = _eval_detector_stream(y11_flat, is_gt=False)
    y11_active_pos, y11_top10_idx, y11_top10_sc, y11_cons = y11_eval.pop("_active_extra")

    # Build qualitative candidate pool from YOLO11m ONNX + Stage 3.5 filtered
    qual_candidates: list[dict[str, Any]] = []
    for local_i, orig_i in enumerate(y11_active_pos):
        item = y11_flat[orig_i]
        crop_i = crop_key_to_idx[item["crop_key"]]
        single_probs = {k: v[crop_i] for k, v in crop_head_out.items() if k.startswith("probs_")}
        pred_attrs = runner.predict_top1_attributes(single_probs)
        qual_candidates.append(
            {
                "img_idx": item["img_idx"],
                "gt_class": item["gt_class"],
                "pred_class": item["pred_class"],
                "class_match": bool(item["class_match"]),
                "iou": float(item["best_iou"]),
                "conf": float(item["confidence"] or 0.0),
                "pred_box": item["pred_box"],
                "cat_cons_10": float(y11_cons[local_i]),
                "pred_attrs": pred_attrs,
                "top5_idx": y11_top10_idx[local_i, :5].tolist(),
                "top5_scores": y11_top10_sc[local_i, :5].tolist(),
            }
        )

    selected_qual = _select_qualitative_cases(qual_candidates)
    _plot_qualitative_grid(
        selected_cases=selected_qual,
        records=records,
        catalog=catalog,
        hm_images_dir=io_paths["hm_images_dir"],
        det_to_hm=det_to_hm,
        out_path=io_paths["fig_qualitative"],
    )

    delta_vs_yw = {
        "delta_gt_box_recall_at_iou50": round(
            y11_eval["gt_box_recall_at_iou50"] - yw_eval["gt_box_recall_at_iou50"], 6
        ),
        "delta_miss_detection_rate": round(
            y11_eval["miss_detection_rate"] - yw_eval["miss_detection_rate"], 6
        ),
        "delta_pred_class_accuracy_on_matched": round(
            y11_eval["pred_class_accuracy_on_matched"] - yw_eval["pred_class_accuracy_on_matched"], 6
        ),
        "delta_e2e_catcons_unfiltered_raw": round(
            y11_eval["unfiltered_raw_siglip"]["end_to_end_cat_consistency_at_10"]
            - yw_eval["unfiltered_raw_siglip"]["end_to_end_cat_consistency_at_10"],
            6,
        ),
        "delta_e2e_catcons_unfiltered_stage35": round(
            y11_eval["unfiltered_stage35"]["end_to_end_cat_consistency_at_10"]
            - yw_eval["unfiltered_stage35"]["end_to_end_cat_consistency_at_10"],
            6,
        ),
        "delta_e2e_catcons_filtered_stage35": round(
            y11_eval["filtered_stage35"]["end_to_end_cat_consistency_at_10"]
            - yw_eval["filtered_stage35"]["end_to_end_cat_consistency_at_10"],
            6,
        ),
    }

    tier_b = {
        "dataset": "fashionpedia_yolo_val",
        "num_images": len(records),
        "total_gt_boxes_raw": raw_gt_boxes,
        "valid_gt_boxes_ge32px": valid_gt_boxes,
        "conf_threshold": conf_th,
        "iou_threshold": iou_th,
        "matching_iou_threshold": 0.50,
        "selected_stage35_alpha": runner.selected_alpha,
        "stage_timings_sec": {
            "yolo_world": yw_sec,
            "yolo11m_onnx_fp16": y11_sec,
            "siglip_crop_encoding": enc_sec,
        },
        "detector_benchmark_reference": {
            "comparison_summary": det_cmp.get("comparison_summary"),
            "zeroshot_per_class": det_cmp.get("comparison_summary", {}).get("models", {}).get("zeroshot_canonical_12"),
            "yolo11m_onnx_per_class_ap50": det_cmp.get("finetuned_onnx_eval", {}).get("per_class_ap50"),
        },
        "gt_box_upper_bound": gt_eval,
        "yolo_world_zeroshot": yw_eval,
        "yolo11m_onnx_fp16": y11_eval,
        "delta_vs_yolo_world": delta_vs_yw,
    }

    _plot_3tier_summary(det_cmp, tier_b, io_paths["fig_summary"])
    runner.unload()
    del catalog, unique_crop_embs, crop_head_out
    gc.collect()

    # Tier C status check (Zero Hallucinated Metrics)
    vn_dir = io_paths["vn_eval_dir"]
    vn_imgs = (
        sorted(
            p
            for p in vn_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if vn_dir.exists()
        else []
    )
    tier_c = {
        "status": "READY_FOR_BLIND_POOLING" if vn_imgs else "AWAITING_VN_PHOTOS",
        "images_dir": vn_dir.as_posix(),
        "num_images": len(vn_imgs),
        "ndcg_at_10": None,
        "cohens_kappa": None,
        "ready_scripts": {
            "generate_pool": ".\\.venv\\Scripts\\python.exe src/cv/vn_pooled_eval.py generate-pool --images-dir data/raw/vn_streetwear",
            "score_ratings": ".\\.venv\\Scripts\\python.exe src/cv/vn_pooled_eval.py score --pool data/raw/vn_streetwear/pooled_eval/blind_pool.json --rater-a ... --rater-b ... --update-3tier-report",
        },
    }

    report = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "tier_a_in_domain_hm": tier_a,
        "tier_b_fashionpedia_cross_domain": tier_b,
        "tier_c_vn_streetwear": tier_c,
        "qualitative_cases": [
            {
                "img_stem": records[c["img_idx"]]["image_stem"],
                "gt_class": c["gt_class"],
                "pred_class": c["pred_class"],
                "iou": c["iou"],
                "conf": c["conf"],
                "cat_cons_10": c["cat_cons_10"],
                "is_failure": bool(c.get("is_failure", False)),
                "predicted_attributes": c["pred_attrs"].model_dump(),
            }
            for c in selected_qual
        ],
        "figures": {
            "summary": io_paths["fig_summary"].as_posix(),
            "qualitative": io_paths["fig_qualitative"].as_posix(),
        },
    }
    io_paths["report"].parent.mkdir(parents=True, exist_ok=True)
    io_paths["report"].write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[TASK-CV-06] Saved 3-tier evaluation report to {io_paths['report']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="TASK-CV-06: 3-Tier Computer Vision Evaluation.")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--fig-out", type=str, default=None)
    parser.add_argument("--qual-fig-out", type=str, default=None)
    args = parser.parse_args()

    run_3tier_cv_evaluation(
        smoke_test=args.smoke_test,
        max_images=args.max_images,
        output_override=args.output,
        fig_override=args.fig_out,
        qual_fig_override=args.qual_fig_out,
    )


if __name__ == "__main__":
    main()
