"""Tier C Evaluation Tooling: VN Streetwear Pooled Blind Evaluation (`nDCG@10` Shared Pool IDCG & Cohen's Kappa)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
from PIL import Image

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import torch  # Ensure CUDA DLL load order on Windows before ONNX/YOLO.

from src.cv.attribute_metric_head import AttrMetricHeadONNXRunner, _l2_normalize_np
from src.cv.detector import GarmentDetector
from src.cv.embedder import MultimodalEmbedder
from src.cv.eval_3tier_cv import load_hm_catalog_for_eval, retrieve_top_k_hm
from src.metrics.cv_metrics import cohens_kappa_summary, ndcg_at_k
from src.utils.config import get_model_config, get_paths_config
from src.utils.seed import seed_everything

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
VN_SYSTEM_KEYS: tuple[str, ...] = (
    "whole_image_siglip_baseline",
    "yolo11m_crop_siglip_raw",
    "full_yolo11m_siglip_stage35_filtered",
)


def _select_primary_box(detections: list[Any], width: int, height: int) -> tuple[tuple[float, float, float, float], str]:
    if not detections:
        return (0.0, 0.0, float(width), float(height)), "other"
    best = max(
        detections,
        key=lambda d: max(1.0, (d.bbox_xyxy[2] - d.bbox_xyxy[0]) * (d.bbox_xyxy[3] - d.bbox_xyxy[1])) * float(d.confidence),
    )
    return tuple(float(v) for v in best.bbox_xyxy), str(best.detector_class)


def generate_vn_common_pool(
    images_dir: str | Path,
    output_dir: str | Path,
    max_images: int = 80,
    top_k: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate deduplicated anonymized Common Pool + rater A/B CSV templates for VN Streetwear photos."""
    seed_everything(seed)
    img_root = Path(images_dir)
    out_root = Path(output_dir)
    if not img_root.exists():
        raise FileNotFoundError(f"VN Streetwear images directory not found: {img_root}")

    img_paths = sorted(
        p for p in img_root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )[: int(max_images)]
    if not img_paths:
        raise FileNotFoundError(f"No image files ({sorted(IMAGE_EXTS)}) found in '{img_root}'.")

    paths = get_paths_config()
    det_cfg = get_model_config()["cv"]["detector"]

    # Phase 1: Detect primary garment box using YOLO11m ONNX FP16
    detector = GarmentDetector(
        weights_path=paths["models"].get("yolo_onnx", "models/yolo11m_fashion_fp16.onnx"),
        device="cuda",
    )
    detector.load()
    whole_imgs: list[Image.Image] = []
    crop_imgs: list[Image.Image] = []
    det_classes: list[str] = []
    for p in img_paths:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            dets = detector.detect(
                rgb,
                conf_threshold=float(det_cfg.get("conf_threshold", 0.28)),
                iou_threshold=float(det_cfg.get("iou_threshold", 0.45)),
            )
            box, det_cls = _select_primary_box(dets, w, h)
            whole_imgs.append(rgb.copy())
            crop_imgs.append(GarmentDetector.crop_box(rgb, box))
            det_classes.append(det_cls)
    detector.unload()

    # Phase 2: Encode whole images and primary crops with FashionSigLIP
    embedder = MultimodalEmbedder(candidate_key="fashion_siglip", device="cuda")
    embedder.load()
    whole_embs = _l2_normalize_np(embedder.encode_images(whole_imgs))
    crop_embs = _l2_normalize_np(embedder.encode_images(crop_imgs))
    embedder.unload()

    # Phase 3: Stage 2.5/3.5 ONNX CPU + retrieve Top-K for all 3 ablation systems
    runner = AttrMetricHeadONNXRunner(
        onnx_path=paths["models"].get("attr_metric_head_onnx", "models/fashion_attr_metric_head.onnx"),
        meta_path=paths["models"].get("attr_metric_head_meta", "models/fashion_attr_metric_head.meta.json"),
    )
    runner.load()
    catalog = load_hm_catalog_for_eval(
        vis_parquet_path=Path(paths["lakehouse"]["gold"]["visual_embeddings"]),
        item_features_path=Path(paths["lakehouse"]["gold"]["item_features_latest"]),
        runner=runner,
    )
    crop_head = runner.predict_batch(crop_embs, batch_size=2048)
    whole_head = runner.predict_batch(whole_embs, batch_size=2048)

    sys1_idx, _ = retrieve_top_k_hm(
        whole_embs, whole_head["refined_emb"], whole_head, catalog, runner, use_stage35=False, filter_classes=None, k_eval=top_k
    )
    sys2_idx, _ = retrieve_top_k_hm(
        crop_embs, crop_head["refined_emb"], crop_head, catalog, runner, use_stage35=False, filter_classes=None, k_eval=top_k
    )
    sys3_idx, _ = retrieve_top_k_hm(
        crop_embs,
        crop_head["refined_emb"],
        crop_head,
        catalog,
        runner,
        use_stage35=True,
        filter_classes=[c if c != "other" else None for c in det_classes],
        top_n=50,
        k_eval=top_k,
    )
    runner.unload()

    aids = catalog["article_ids"]
    rel_paths = catalog["image_rel_paths"]
    prod_names = catalog["prod_names"]
    ptypes = catalog["product_type_names"]
    colours = catalog["colour_group_names"]

    rng = random.Random(seed)
    queries: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for q_i, img_p in enumerate(img_paths):
        qid = f"vn_{q_i:03d}_{img_p.stem}"
        rankings = {
            VN_SYSTEM_KEYS[0]: [str(aids[idx]) for idx in sys1_idx[q_i].tolist()],
            VN_SYSTEM_KEYS[1]: [str(aids[idx]) for idx in sys2_idx[q_i].tolist()],
            VN_SYSTEM_KEYS[2]: [str(aids[idx]) for idx in sys3_idx[q_i].tolist()],
        }
        seen: set[int] = set()
        pool_indices: list[int] = []
        for idx in sys1_idx[q_i].tolist() + sys2_idx[q_i].tolist() + sys3_idx[q_i].tolist():
            if idx not in seen:
                seen.add(idx)
                pool_indices.append(idx)
        rng.shuffle(pool_indices)

        blind_cands: list[dict[str, Any]] = []
        for cat_i in pool_indices:
            cand = {
                "article_id": str(aids[cat_i]),
                "image_rel_path": str(rel_paths[cat_i]),
                "prod_name": str(prod_names[cat_i]),
                "product_type_name": str(ptypes[cat_i]),
                "colour_group_name": str(colours[cat_i]),
            }
            blind_cands.append(cand)
            csv_rows.append(
                {
                    "query_id": qid,
                    "image_name": img_p.name,
                    "detector_class": det_classes[q_i],
                    **cand,
                    "relevance_0_to_3": "",
                }
            )

        queries.append(
            {
                "query_id": qid,
                "image_name": img_p.name,
                "image_path": img_p.as_posix(),
                "detector_class": det_classes[q_i],
                "system_rankings": rankings,
                "blind_candidates": blind_cands,
            }
        )

    out_root.mkdir(parents=True, exist_ok=True)
    pool_path = out_root / "blind_pool.json"
    pool_payload = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "systems": list(VN_SYSTEM_KEYS),
        "top_k": int(top_k),
        "num_queries": len(queries),
        "total_pool_pairs": len(csv_rows),
        "queries": queries,
    }
    pool_path.write_text(json.dumps(pool_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fieldnames = [
        "query_id",
        "image_name",
        "detector_class",
        "article_id",
        "image_rel_path",
        "prod_name",
        "product_type_name",
        "colour_group_name",
        "relevance_0_to_3",
    ]
    rater_a_path = out_root / "rater_a_template.csv"
    rater_b_path = out_root / "rater_b_template.csv"
    for r_path in (rater_a_path, rater_b_path):
        with r_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    return {
        "pool_path": pool_path.as_posix(),
        "rater_a_template": rater_a_path.as_posix(),
        "rater_b_template": rater_b_path.as_posix(),
        "num_queries": len(queries),
        "total_pool_pairs": len(csv_rows),
    }


def _read_rater_csv(csv_path: Path) -> dict[tuple[str, str], int]:
    ratings: dict[tuple[str, str], int] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            qid = str(row["query_id"]).strip()
            aid = str(row["article_id"]).strip()
            raw_val = str(row["relevance_0_to_3"]).strip()
            if raw_val == "":
                raise ValueError(f"Missing relevance_0_to_3 in '{csv_path}' for ({qid}, {aid}).")
            val = int(raw_val)
            if val not in {0, 1, 2, 3}:
                raise ValueError(
                    f"Invalid relevance_0_to_3={val} in '{csv_path}' for ({qid}, {aid}); expected 0..3."
                )
            ratings[(qid, aid)] = val
    return ratings


def _quadratic_weighted_kappa(rater_a: list[int], rater_b: list[int]) -> float | None:
    n = len(rater_a)
    if n == 0:
        return None
    a = np.asarray(rater_a, dtype=np.int64)
    b = np.asarray(rater_b, dtype=np.int64)
    o_mat = np.zeros((4, 4), dtype=np.float64)
    for x, y in zip(a.tolist(), b.tolist()):
        o_mat[x, y] += 1.0
    hist_a = np.bincount(a, minlength=4).astype(np.float64)
    hist_b = np.bincount(b, minlength=4).astype(np.float64)
    e_mat = np.outer(hist_a, hist_b) / float(n)
    w_mat = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            w_mat[i, j] = ((i - j) ** 2) / 9.0
    denom = float(np.sum(w_mat * e_mat))
    if denom <= 1e-12:
        return None
    return float(1.0 - np.sum(w_mat * o_mat) / denom)


def score_vn_blind_ratings(
    pool_path: str | Path,
    rater_a_csv: str | Path,
    rater_b_csv: str | Path,
    output_path: str | Path,
    update_3tier_report: bool = False,
    three_tier_report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score blind dual-rater VN Streetwear evaluations using Shared Pool IDCG nDCG@10 & Cohen's Kappa."""
    pool_p = Path(pool_path)
    pool = json.loads(pool_p.read_text(encoding="utf-8"))
    ra = _read_rater_csv(Path(rater_a_csv))
    rb = _read_rater_csv(Path(rater_b_csv))

    expected_keys: list[tuple[str, str]] = []
    for q in pool["queries"]:
        qid = str(q["query_id"])
        for c in q["blind_candidates"]:
            expected_keys.append((qid, str(c["article_id"])))

    if set(ra.keys()) != set(expected_keys) or set(rb.keys()) != set(expected_keys):
        raise ValueError("Rater CSV keys do not match blind_pool.json (query_id, article_id) pairs.")

    a_scores = [ra[k] for k in expected_keys]
    b_scores = [rb[k] for k in expected_keys]
    kappa_exact = cohens_kappa_summary(a_scores, b_scores)
    qwk = _quadratic_weighted_kappa(a_scores, b_scores)
    consensus = {k: 0.5 * (ra[k] + rb[k]) for k in expected_keys}

    sys_names = [str(s) for s in pool["systems"]]
    system_metrics: dict[str, Any] = {}
    for sys_name in sys_names:
        ndcgs: list[float] = []
        p5_ge2: list[float] = []
        mrr10_ge2: list[float] = []

        for q in pool["queries"]:
            qid = str(q["query_id"])
            pool_rels = [consensus[(qid, str(c["article_id"]))] for c in q["blind_candidates"]]
            ranked_aids = [str(aid) for aid in q["system_rankings"][sys_name]]
            pred_rels = [consensus[(qid, aid)] for aid in ranked_aids]

            ndcgs.append(ndcg_at_k(pred_rels, ideal_relevances=pool_rels, k=10))
            top5 = pred_rels[:5]
            p5_ge2.append(sum(1 for r in top5 if r >= 2.0) / float(max(1, len(top5))))
            rr = 0.0
            for rank_1, rel in enumerate(pred_rels[:10], start=1):
                if rel >= 2.0:
                    rr = 1.0 / float(rank_1)
                    break
            mrr10_ge2.append(rr)

        system_metrics[sys_name] = {
            "ndcg_at_10": round(float(np.mean(ndcgs)), 6),
            "precision_at_5_ge2": round(float(np.mean(p5_ge2)), 6),
            "mrr_at_10_ge2": round(float(np.mean(mrr10_ge2)), 6),
        }

    result = {
        "status": "DONE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "num_queries": len(pool["queries"]),
        "total_rated_pairs": len(expected_keys),
        "inter_annotator_agreement": {
            "cohens_kappa_exact": round(float(kappa_exact["kappa"]), 6) if kappa_exact["kappa"] is not None else None,
            "cohens_kappa_quadratic_weighted": round(float(qwk), 6) if qwk is not None else None,
            "observed_agreement": round(float(kappa_exact["observed_agreement"]), 6),
            "expected_agreement": round(float(kappa_exact["expected_agreement"]), 6),
            "status": kappa_exact["status"],
        },
        "systems": system_metrics,
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    if update_3tier_report:
        report_p = Path(
            three_tier_report_path
            or (Path(get_paths_config()["reports"]["tables_dir"]) / "cv_3tier_evaluation.json")
        )
        if report_p.exists():
            full_rep = json.loads(report_p.read_text(encoding="utf-8"))
            full_rep["tier_c_vn_streetwear"] = {
                "status": "DONE",
                "num_images": len(pool["queries"]),
                "ndcg_at_10": {k: v["ndcg_at_10"] for k, v in system_metrics.items()},
                "cohens_kappa": result["inter_annotator_agreement"]["cohens_kappa_exact"],
                "full_tier_c_summary": result,
            }
            report_p.write_text(json.dumps(full_rep, indent=2, ensure_ascii=False), encoding="utf-8")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier C VN Streetwear Pooled Blind Evaluation Tool.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-pool", help="Generate anonymized Common Pool & rater CSV templates.")
    p_gen.add_argument("--images-dir", type=str, default="data/raw/vn_streetwear")
    p_gen.add_argument("--output-dir", type=str, default="data/raw/vn_streetwear/pooled_eval")
    p_gen.add_argument("--max-images", type=int, default=80)
    p_gen.add_argument("--top-k", type=int, default=10)
    p_gen.add_argument("--seed", type=int, default=42)

    p_sc = sub.add_parser("score", help="Score dual-rater blind CSVs with Shared Pool IDCG nDCG@10 & Kappa.")
    p_sc.add_argument("--pool", type=str, required=True)
    p_sc.add_argument("--rater-a", type=str, required=True)
    p_sc.add_argument("--rater-b", type=str, required=True)
    p_sc.add_argument("--output", type=str, default="reports/tables/vn_streetwear_eval.json")
    p_sc.add_argument("--update-3tier-report", action="store_true")
    p_sc.add_argument("--three-tier-report", type=str, default=None)

    args = parser.parse_args()
    if args.command == "generate-pool":
        res = generate_vn_common_pool(
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            max_images=args.max_images,
            top_k=args.top_k,
            seed=args.seed,
        )
        print(f"[vn_pooled_eval] Generated Common Pool: {res}")
    elif args.command == "score":
        res = score_vn_blind_ratings(
            pool_path=args.pool,
            rater_a_csv=args.rater_a,
            rater_b_csv=args.rater_b,
            output_path=args.output,
            update_3tier_report=args.update_3tier_report,
            three_tier_report_path=args.three_tier_report,
        )
        print(f"[vn_pooled_eval] Scored Tier C: {res}")


if __name__ == "__main__":
    main()
