"""TASK-CV-02: Zero-Shot Multimodal Encoder Benchmark (CLIP, SigLIP-2, FashionSigLIP, FashionCLIP).

Evaluates candidates on `data/splits/hm_split_v1.parquet` (`val` or `test` split):
- T2I Recall@1, Recall@5, Recall@10 (exact article_id)
- T2I ProductCode Recall@10
- I2I Precision@10 (type + colour, over queries with >=1 other matching catalog item)
- I2I Precision@10 (detector_class)
- Throughput (images/sec), avg latency (ms), peak VRAM (MB)
- Top-5 worst `product_type_name` by T2I Recall@10 for GATE-CV-1 error analysis.

Supports both lightweight local smoke tests (`--smoke-test --limit 200`) and full Colab L4 runs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.cv.embedder import MultimodalEmbedder, build_hm_article_caption
from src.utils.config import get_model_config, get_paths_config
from src.utils.seed import seed_everything


def resolve_benchmark_output_path(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> Path:
    """Resolve isolated smoke output vs production report path."""
    prod_out = Path(paths["reports"]["tables_dir"]) / "cv_zeroshot_benchmark.json"
    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_out = smoke_base / "reports" / "cv_zeroshot_benchmark_smoke.json"

    if not smoke_test:
        return Path(output_override) if output_override else prod_out

    out_path = Path(output_override) if output_override else smoke_out
    if out_path.resolve() == prod_out.resolve():
        raise ValueError(
            f"Safety violation (A03): smoke run cannot overwrite production report '{prod_out}'."
        )
    return out_path


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype(np.float32)


def compute_zeroshot_retrieval_metrics(
    image_embs: np.ndarray,
    text_embs: np.ndarray,
    metadata_df: pd.DataFrame,
    query_chunk_size: int = 1024,
) -> dict[str, Any]:
    """Compute exact T2I Recall@K and self-excluded I2I Precision@10 from aligned embeddings.

    `image_embs` and `text_embs` must be shape `(N, D)` aligned row-for-row with `metadata_df`.
    """
    n = len(metadata_df)
    if n < 2:
        raise ValueError(f"Need at least 2 items for retrieval evaluation, got {n}.")
    if image_embs.shape != text_embs.shape or image_embs.shape[0] != n:
        raise ValueError(
            f"Shape mismatch: image_embs={image_embs.shape}, text_embs={text_embs.shape}, rows={n}."
        )

    img_norm = _l2_normalize(np.asarray(image_embs, dtype=np.float32))
    txt_norm = _l2_normalize(np.asarray(text_embs, dtype=np.float32))

    pcodes = metadata_df["product_code"].astype(str).tolist()
    ptypes = metadata_df["product_type_name"].astype(str).tolist()
    colours = metadata_df["colour_group_name"].astype(str).tolist()
    det_classes = metadata_df["detector_class"].astype(str).tolist()

    tc_pairs = list(zip(ptypes, colours))
    tc_counts = Counter(tc_pairs)
    det_counts = Counter(det_classes)

    t2i_r1 = 0
    t2i_r5 = 0
    t2i_r10 = 0
    t2i_pcode_r10 = 0

    i2i_tc_prec_sum = 0.0
    i2i_tc_valid = 0
    i2i_det_prec_sum = 0.0
    i2i_det_valid = 0

    ptype_hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [hits, total]

    k_t2i = min(10, n)
    k_i2i = min(10, n - 1)

    for start in range(0, n, query_chunk_size):
        end = min(n, start + query_chunk_size)

        # 1. T2I Retrieval
        s_t2i = txt_norm[start:end] @ img_norm.T  # (C, N)
        top_t2i = np.argsort(-s_t2i, axis=1, kind="mergesort")[:, :k_t2i]

        for r_idx, global_idx in enumerate(range(start, end)):
            preds = top_t2i[r_idx]
            hit1 = int(preds[0] == global_idx)
            hit5 = int(global_idx in preds[: min(5, k_t2i)])
            hit10 = int(global_idx in preds)
            t2i_r1 += hit1
            t2i_r5 += hit5
            t2i_r10 += hit10

            q_pcode = pcodes[global_idx]
            if any(pcodes[j] == q_pcode for j in preds):
                t2i_pcode_r10 += 1

            pt = ptypes[global_idx]
            ptype_hits[pt][0] += hit10
            ptype_hits[pt][1] += 1

        # 2. I2I Retrieval (strictly exclude self query index)
        s_i2i = img_norm[start:end] @ img_norm.T  # (C, N)
        for r_idx, global_idx in enumerate(range(start, end)):
            s_i2i[r_idx, global_idx] = -np.inf

        top_i2i = np.argsort(-s_i2i, axis=1, kind="mergesort")[:, :k_i2i]
        for r_idx, global_idx in enumerate(range(start, end)):
            preds = top_i2i[r_idx]

            q_tc = tc_pairs[global_idx]
            if tc_counts[q_tc] >= 2:
                hits_tc = sum(1 for j in preds if tc_pairs[j] == q_tc)
                i2i_tc_prec_sum += hits_tc / float(k_i2i)
                i2i_tc_valid += 1

            q_det = det_classes[global_idx]
            if det_counts[q_det] >= 2:
                hits_det = sum(1 for j in preds if det_classes[j] == q_det)
                i2i_det_prec_sum += hits_det / float(k_i2i)
                i2i_det_valid += 1

    # Top-5 worst product_type_name by T2I Recall@10 (prefer types with >=5 queries if available)
    min_support = 5 if any(v[1] >= 5 for v in ptype_hits.values()) else 1
    ptype_stats = [
        {
            "product_type_name": pt,
            "query_count": tot,
            "t2i_recall_at_10": round(hits / float(tot), 6),
        }
        for pt, (hits, tot) in ptype_hits.items()
        if tot >= min_support
    ]
    ptype_stats.sort(key=lambda d: (d["t2i_recall_at_10"], -d["query_count"], d["product_type_name"]))

    return {
        "num_queries": n,
        "t2i_recall_at_1": round(t2i_r1 / float(n), 6),
        "t2i_recall_at_5": round(t2i_r5 / float(n), 6),
        "t2i_recall_at_10": round(t2i_r10 / float(n), 6),
        "t2i_product_code_recall_at_10": round(t2i_pcode_r10 / float(n), 6),
        "i2i_precision_at_10_type_colour": round(
            i2i_tc_prec_sum / float(i2i_tc_valid) if i2i_tc_valid > 0 else 0.0, 6
        ),
        "valid_i2i_type_colour_queries": i2i_tc_valid,
        "i2i_precision_at_10_detector_class": round(
            i2i_det_prec_sum / float(i2i_det_valid) if i2i_det_valid > 0 else 0.0, 6
        ),
        "valid_i2i_detector_queries": i2i_det_valid,
        "worst_5_product_types_by_t2i_r10": ptype_stats[:5],
    }


def _load_split_samples(
    split_parquet: Path,
    images_dir: Path,
    split_name: str,
    limit: int | None,
    seed: int,
) -> pd.DataFrame:
    df = pd.read_parquet(split_parquet)
    sub = df[(df["split"] == split_name) & (df["has_image"] == True)].copy()  # noqa: E712
    sub = sub.sort_values("article_id", kind="mergesort").reset_index(drop=True)
    if limit is not None and limit < len(sub):
        sub = sub.sample(n=limit, random_state=seed).sort_values("article_id", kind="mergesort").reset_index(
            drop=True
        )
    sub["abs_image_path"] = [str(images_dir / rel) for rel in sub["image_rel_path"].astype(str)]
    return sub


def _encode_dataset_with_embedder(
    embedder: MultimodalEmbedder,
    df_sub: pd.DataFrame,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    import torch

    use_cuda = embedder.device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    embedder.load()
    load_sec = time.perf_counter() - t_load0

    captions = [build_hm_article_caption(row) for row in df_sub.to_dict(orient="records")]
    img_paths = df_sub["abs_image_path"].tolist()
    n = len(df_sub)

    img_batches: list[np.ndarray] = []
    txt_batches: list[np.ndarray] = []

    t_img0 = time.perf_counter()
    for i in range(0, n, batch_size):
        batch_paths = img_paths[i : i + batch_size]
        pil_imgs: list[Image.Image] = []
        for p in batch_paths:
            with Image.open(p) as im:
                pil_imgs.append(im.convert("RGB"))
        img_batches.append(embedder.encode_images(pil_imgs))
    if use_cuda:
        torch.cuda.synchronize()
    img_sec = max(1e-6, time.perf_counter() - t_img0)

    t_txt0 = time.perf_counter()
    for i in range(0, n, batch_size):
        txt_batches.append(embedder.encode_texts(captions[i : i + batch_size]))
    if use_cuda:
        torch.cuda.synchronize()
    txt_sec = max(1e-6, time.perf_counter() - t_txt0)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if use_cuda else 0.0
    )
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"

    image_embs = np.vstack(img_batches)
    text_embs = np.vstack(txt_batches)

    hw_stats = {
        "load_sec": round(load_sec, 3),
        "encode_images_sec": round(img_sec, 3),
        "encode_texts_sec": round(txt_sec, 3),
        "images_per_sec": round(n / img_sec, 2),
        "avg_image_latency_ms": round(1000.0 * img_sec / n, 3),
        "peak_vram_mb": peak_vram_mb,
        "device_name": device_name,
        "dtype": embedder.dtype_name,
    }
    return image_embs, text_embs, hw_stats


def run_zeroshot_benchmark(
    split_parquet: str | None = None,
    images_dir: str | None = None,
    split_name: str = "val",
    model_keys: list[str] | None = None,
    batch_size: int = 64,
    limit: int | None = None,
    smoke_test: bool = False,
    output_override: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Run zero-shot benchmark across candidate encoders and write JSON summary."""
    import torch

    t_start = time.perf_counter()
    paths = get_paths_config()
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    if smoke_test and limit is None:
        limit = 200
    if smoke_test and batch_size > 32:
        batch_size = 32

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    split_pq = Path(split_parquet or paths["splits"]["hm_product_split"])
    img_dir = Path(images_dir or paths["raw"]["images_dir"])
    out_path = resolve_benchmark_output_path(
        paths, smoke_test=smoke_test, output_override=output_override
    )

    candidates = model_keys or list(model_cfg["cv"]["zeroshot_candidates"].keys())
    df_sub = _load_split_samples(split_pq, img_dir, split_name=split_name, limit=limit, seed=seed)

    results: dict[str, Any] = {}
    for key in candidates:
        spec = model_cfg["cv"]["zeroshot_candidates"][key]
        print(f"[TASK-CV-02] Benchmarking '{key}' ({spec['model_id']}, provider={spec.get('provider', 'transformers')}) on {len(df_sub)} '{split_name}' images...")
        embedder = MultimodalEmbedder(candidate_key=key, device=resolved_device)
        try:
            img_embs, txt_embs, hw_stats = _encode_dataset_with_embedder(
                embedder, df_sub=df_sub, batch_size=batch_size
            )
            metrics = compute_zeroshot_retrieval_metrics(img_embs, txt_embs, df_sub)
            results[key] = {
                "status": "OK",
                "provider": embedder.provider,
                "model_id": embedder.model_id,
                "embed_dim": int(img_embs.shape[1]),
                "hardware": hw_stats,
                "metrics": metrics,
            }
            print(
                f"  -> {key}: T2I R@10={metrics['t2i_recall_at_10']:.4f}, "
                f"I2I P@10(tc)={metrics['i2i_precision_at_10_type_colour']:.4f}, "
                f"speed={hw_stats['images_per_sec']} img/s, VRAM={hw_stats['peak_vram_mb']} MB"
            )
        except Exception as exc:
            results[key] = {
                "status": "ERROR",
                "provider": embedder.provider,
                "model_id": embedder.model_id,
                "error": str(exc),
            }
            print(f"  -> {key} ERROR: {exc}")
        finally:
            embedder.unload()

    # Select best model by T2I Recall@10 (tie-break I2I P@10 type+colour)
    ok_models = [(k, v) for k, v in results.items() if v.get("status") == "OK"]
    best_key = None
    gate_cv1_preview = None
    if ok_models:
        best_key, best_entry = max(
            ok_models,
            key=lambda kv: (
                kv[1]["metrics"]["t2i_recall_at_10"],
                kv[1]["metrics"]["i2i_precision_at_10_type_colour"],
            ),
        )
        gate_cv1_preview = {
            "best_model_key": best_key,
            "best_t2i_recall_at_10": best_entry["metrics"]["t2i_recall_at_10"],
            "trigger_threshold_t2i_r10_lt_0_35": best_entry["metrics"]["t2i_recall_at_10"] < 0.35,
            "worst_5_product_types_by_t2i_r10": best_entry["metrics"]["worst_5_product_types_by_t2i_r10"],
        }

    elapsed_sec = round(time.perf_counter() - t_start, 3)
    report = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "elapsed_sec": elapsed_sec,
        "split": split_name,
        "num_images": int(len(df_sub)),
        "batch_size": batch_size,
        "split_parquet": str(split_pq),
        "images_dir": str(img_dir),
        "best_model_key": best_key,
        "gate_cv1_analysis": gate_cv1_preview,
        "models": results,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"[TASK-CV-02] Zero-shot benchmark saved to {out_path} ({elapsed_sec:.2f}s)")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Zero-shot Multimodal Encoders on H&M split.")
    parser.add_argument("--split-parquet", type=str, default=None)
    parser.add_argument("--images-dir", type=str, default=None)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run_zeroshot_benchmark(
        split_parquet=args.split_parquet,
        images_dir=args.images_dir,
        split_name=args.split,
        model_keys=args.models,
        batch_size=args.batch_size,
        limit=args.limit,
        smoke_test=args.smoke_test,
        output_override=args.output,
        device=args.device,
    )


if __name__ == "__main__":
    main()
