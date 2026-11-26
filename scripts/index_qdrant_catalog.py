"""TASK-CV-03: Index 105K H&M Visual Embeddings into Qdrant, Benchmark FP32 vs INT8, & Verify FastAPI Vertical Slice.

Supports:
- `--smoke-test --limit 500`: isolated indexing into `hm_products_smoke` and output to `data/lakehouse_smoke/reports/qdrant_benchmark_smoke.json`.
- Full run (`--recreate --num-queries 300`): indexes 105,099 `Marqo/marqo-fashionSigLIP` 768d vectors into `hm_products`,
  benchmarks 4 search modes (`fp32_exact`, `hnsw_fp32`, `hnsw_int8_no_rescore`, `hnsw_int8_rescore_2x`) + 2 filtered ANN queries,
  measures Docker Qdrant RAM footprint, and runs live FastAPI `/api/v1/visual-search` vertical-slice verification.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.contracts.schemas import QdrantProductPayload, VALID_DETECTOR_CLASSES
from src.cv.qdrant_indexer import QdrantCatalogStore, build_payload_filter
from src.utils.config import get_model_config, get_paths_config
from src.utils.id_utils import extract_product_code, normalize_article_id
from src.utils.seed import seed_everything


def resolve_qdrant_targets(
    paths: dict[str, Any],
    smoke_test: bool = False,
    collection_override: str | None = None,
    output_override: str | None = None,
) -> tuple[str, Path]:
    """Resolve Qdrant collection name and report output path with strict smoke isolation (A03)."""
    prod_collection = "hm_products"
    prod_out = Path(paths["reports"]["tables_dir"]) / "qdrant_benchmark.json"
    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_out = smoke_base / "reports" / "qdrant_benchmark_smoke.json"

    if not smoke_test:
        col = collection_override or prod_collection
        out = Path(output_override) if output_override else prod_out
        return col, out

    col = collection_override or "hm_products_smoke"
    out = Path(output_override) if output_override else smoke_out
    if col == prod_collection:
        raise ValueError(
            f"Safety violation (A03): smoke run cannot target production collection '{prod_collection}'."
        )
    if out.resolve() == prod_out.resolve():
        raise ValueError(
            f"Safety violation (A03): smoke run cannot overwrite production report '{prod_out}'."
        )
    return col, out


def validate_visual_embeddings_table(
    table_or_df: pa.Table | pd.DataFrame,
    expected_dim: int = 768,
    expected_encoder_id: str | None = None,
    expected_count: int | None = None,
) -> tuple[list[str], np.ndarray, str]:
    """Validate visual embeddings contract: 10-digit article_id, consistent encoder_model_id, finite 768d vectors."""
    if isinstance(table_or_df, pd.DataFrame):
        required = {"article_id", "encoder_model_id", "visual_emb"}
        missing = required - set(table_or_df.columns)
        if missing:
            raise ValueError(f"visual_embeddings is missing required columns: {sorted(missing)}")
        n = len(table_or_df)
        raw_ids = table_or_df["article_id"].tolist()
        raw_encoders = table_or_df["encoder_model_id"].tolist()
        raw_vecs = table_or_df["visual_emb"].tolist()
    elif isinstance(table_or_df, pa.Table):
        required = {"article_id", "encoder_model_id", "visual_emb"}
        missing = required - set(table_or_df.column_names)
        if missing:
            raise ValueError(f"visual_embeddings is missing required columns: {sorted(missing)}")
        n = table_or_df.num_rows
        raw_ids = table_or_df["article_id"].to_pylist()
        raw_encoders = table_or_df["encoder_model_id"].to_pylist()
        emb_col = table_or_df["visual_emb"].combine_chunks()
        if emb_col.null_count > 0:
            raise ValueError(f"visual_emb contains {emb_col.null_count} null rows.")
        if pa.types.is_fixed_size_list(emb_col.type):
            list_size = int(emb_col.type.list_size)
            if list_size != int(expected_dim):
                raise ValueError(
                    f"visual_emb dimension mismatch: expected {expected_dim}, got {list_size}."
                )
            flat_vals = emb_col.values
            if flat_vals.null_count > 0:
                raise ValueError("visual_emb contains null scalar elements.")
            vectors = np.asarray(flat_vals.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(
                n, expected_dim
            )
            raw_vecs = None
        else:
            raw_vecs = emb_col.to_pylist()
    else:
        raise TypeError(f"Unsupported table type: {type(table_or_df)!r}")

    if n == 0:
        raise ValueError("visual_embeddings table is empty.")
    if expected_count is not None and n != expected_count:
        raise ValueError(f"Expected {expected_count} rows in visual_embeddings, got {n}.")

    article_ids: list[str] = []
    seen_ids: set[str] = set()
    for idx, aid in enumerate(raw_ids):
        if not isinstance(aid, str) or len(aid) != 10 or not aid.isdigit() or int(aid) <= 0:
            raise ValueError(
                f"Invalid article_id at row {idx}: {aid!r} (must be a 10-character zero-padded digit string)."
            )
        norm = normalize_article_id(aid)
        if norm in seen_ids:
            raise ValueError(f"Duplicate article_id '{norm}' found in visual_embeddings.")
        seen_ids.add(norm)
        article_ids.append(norm)

    distinct_encoders = {str(e).strip() for e in raw_encoders if e is not None and str(e).strip()}
    if len(distinct_encoders) != 1:
        raise ValueError(
            f"Expected exactly 1 non-empty encoder_model_id across rows, got {sorted(distinct_encoders)}."
        )
    encoder_id = next(iter(distinct_encoders))
    if expected_encoder_id is not None and encoder_id != expected_encoder_id:
        raise ValueError(
            f"encoder_model_id mismatch: expected '{expected_encoder_id}', got '{encoder_id}'."
        )

    if isinstance(table_or_df, pd.DataFrame) or raw_vecs is not None:
        assert raw_vecs is not None
        rows_arr: list[np.ndarray] = []
        for idx, vec in enumerate(raw_vecs):
            if vec is None:
                raise ValueError(f"visual_emb is None at row {idx}.")
            arr = np.asarray(vec, dtype=np.float32)
            if arr.ndim != 1 or arr.shape[0] != int(expected_dim):
                raise ValueError(
                    f"visual_emb dimension mismatch at row {idx}: expected ({expected_dim},), got {arr.shape}."
                )
            rows_arr.append(arr)
        vectors = np.vstack(rows_arr).astype(np.float32)

    if not np.isfinite(vectors).all():
        raise ValueError("visual_emb contains NaN or Inf values.")
    norms = np.linalg.norm(vectors, axis=1)
    if bool((norms <= 1e-6).any()):
        raise ValueError("visual_emb contains zero-norm vector(s).")

    return article_ids, np.ascontiguousarray(vectors, dtype=np.float32), encoder_id


def compute_recall_at_k(
    exact_ids: Sequence[Sequence[int]],
    approx_ids: Sequence[Sequence[int]],
    k: int = 10,
) -> float:
    """Compute average Recall@K of `approx_ids` against `exact_ids` ground truth."""
    if len(exact_ids) != len(approx_ids):
        raise ValueError(
            f"Query count mismatch: exact={len(exact_ids)} vs approx={len(approx_ids)}."
        )
    if not exact_ids:
        return 0.0
    recalls: list[float] = []
    for ex, ap in zip(exact_ids, approx_ids):
        ex_set = set(ex[:k])
        ap_set = set(ap[:k])
        if not ex_set:
            continue
        recalls.append(len(ex_set & ap_set) / float(len(ex_set)))
    return round(sum(recalls) / float(len(recalls)), 6) if recalls else 0.0


def compute_latency_percentiles(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Compute mean, p50, p95, p99, min, and max latency in milliseconds."""
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _active_delta_parquet_files(delta_dir: Path) -> list[str]:
    """Resolve active Parquet file paths from a Delta Lake table log without launching Spark."""
    log_dir = delta_dir / "_delta_log"
    if not log_dir.exists():
        return sorted(str(p) for p in delta_dir.rglob("*.parquet"))

    active_rel: set[str] = set()
    for log_file in sorted(log_dir.glob("*.json")):
        with log_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "add" in rec and "path" in rec["add"]:
                    active_rel.add(rec["add"]["path"])
                elif "remove" in rec and "path" in rec["remove"]:
                    active_rel.discard(rec["remove"]["path"])

    if not active_rel:
        return sorted(str(p) for p in delta_dir.rglob("*.parquet"))
    return sorted(str(delta_dir / rel) for rel in active_rel)


def _accumulate_prices_from_parquet_files(
    parquet_files: list[str],
    sorted_ids: list[str],
    id_set_arrow: pa.Array,
    sum_arr: np.ndarray,
    cnt_arr: np.ndarray,
) -> None:
    n_ids = len(sorted_ids)
    for pf in parquet_files:
        dataset = ds.dataset(pf, format="parquet")
        scanner = dataset.scanner(columns=["article_id", "price"], batch_size=262144)
        for batch in scanner.to_batches():
            idx_col = pc.index_in(batch["article_id"], value_set=id_set_arrow)
            valid_mask = pc.is_valid(idx_col)
            if not bool(pc.any(valid_mask).as_py()):
                continue
            valid_idx = pc.filter(idx_col, valid_mask).to_numpy(zero_copy_only=False).astype(np.int64)
            valid_prices = (
                pc.filter(batch["price"], valid_mask).to_numpy(zero_copy_only=False).astype(np.float64)
            )
            finite_mask = np.isfinite(valid_prices) & (valid_prices >= 0.0)
            if not bool(finite_mask.all()):
                valid_idx = valid_idx[finite_mask]
                valid_prices = valid_prices[finite_mask]
            if len(valid_idx) == 0:
                continue
            sum_arr += np.bincount(valid_idx, weights=valid_prices, minlength=n_ids)
            cnt_arr += np.bincount(valid_idx, minlength=n_ids)


def compute_reference_prices(
    tx_delta_dir: Path,
    article_ids: Sequence[str],
    recent_week_cutoff: int = 93,
) -> dict[str, float]:
    """Compute lightweight average transaction prices from Silver Delta without starting Spark."""
    if not tx_delta_dir.exists():
        return {}

    sorted_ids = sorted(set(article_ids))
    n_ids = len(sorted_ids)
    id_set_arrow = pa.array(sorted_ids, type=pa.string())
    sum_arr = np.zeros(n_ids, dtype=np.float64)
    cnt_arr = np.zeros(n_ids, dtype=np.int64)

    all_files = _active_delta_parquet_files(tx_delta_dir)
    recent_files: list[str] = []
    older_files: list[str] = []
    for f in all_files:
        norm_f = f.replace("\\", "/")
        if "week_num=" in norm_f:
            try:
                wk_str = norm_f.split("week_num=")[1].split("/")[0]
                if int(wk_str) >= recent_week_cutoff:
                    recent_files.append(f)
                else:
                    older_files.append(f)
                continue
            except ValueError:
                pass
        recent_files.append(f)

    if recent_files:
        _accumulate_prices_from_parquet_files(recent_files, sorted_ids, id_set_arrow, sum_arr, cnt_arr)

    missing_mask = cnt_arr == 0
    if older_files and bool(missing_mask.any()):
        missing_ids = [sorted_ids[i] for i in np.flatnonzero(missing_mask)]
        missing_set = pa.array(missing_ids, type=pa.string())
        m_sum = np.zeros(len(missing_ids), dtype=np.float64)
        m_cnt = np.zeros(len(missing_ids), dtype=np.int64)
        _accumulate_prices_from_parquet_files(older_files, missing_ids, missing_set, m_sum, m_cnt)
        for local_i, global_i in enumerate(np.flatnonzero(missing_mask)):
            sum_arr[global_i] = m_sum[local_i]
            cnt_arr[global_i] = m_cnt[local_i]

    prices: dict[str, float] = {}
    for i, aid in enumerate(sorted_ids):
        if cnt_arr[i] > 0:
            prices[aid] = round(float(sum_arr[i] / cnt_arr[i]), 6)
        else:
            prices[aid] = 0.0
    return prices


def load_catalog_metadata(
    split_parquet: Path,
    silver_articles_dir: Path,
    tx_delta_dir: Path,
    article_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Load merged catalog metadata + reference prices for the target `article_ids`."""
    split_df = pd.read_parquet(
        split_parquet,
        columns=[
            "article_id",
            "product_code",
            "prod_name",
            "detector_class",
            "product_type_name",
            "colour_group_name",
            "graphical_appearance_name",
            "index_group_name",
            "image_rel_path",
            "split",
        ],
    )

    pg_map: dict[str, str] = {}
    if silver_articles_dir.exists():
        art_files = _active_delta_parquet_files(silver_articles_dir)
        if art_files:
            art_tbl = pq.read_table(art_files, columns=["article_id", "product_group_name"])
            for aid, pg in zip(art_tbl["article_id"].to_pylist(), art_tbl["product_group_name"].to_pylist()):
                pg_map[str(aid)] = str(pg or "")

    prices = compute_reference_prices(tx_delta_dir, article_ids)

    target_set = set(article_ids)
    meta_by_id: dict[str, dict[str, Any]] = {}
    for row in split_df.to_dict(orient="records"):
        aid = str(row["article_id"])
        if aid not in target_set:
            continue
        det = str(row.get("detector_class") or "other")
        if det not in VALID_DETECTOR_CLASSES:
            det = "other"
        meta_by_id[aid] = {
            "article_id": aid,
            "product_code": str(row.get("product_code") or extract_product_code(aid)),
            "prod_name": str(row.get("prod_name") or ""),
            "detector_class": det,
            "product_type_name": str(row.get("product_type_name") or ""),
            "product_group_name": pg_map.get(aid, ""),
            "colour_group_name": str(row.get("colour_group_name") or ""),
            "graphical_appearance_name": str(row.get("graphical_appearance_name") or ""),
            "index_group_name": str(row.get("index_group_name") or ""),
            "price": float(prices.get(aid, 0.0)),
            "image_rel_path": str(row.get("image_rel_path") or ""),
            "split": str(row.get("split") or ""),
        }
    return meta_by_id


def _run_qdrant_query_benchmark(
    store: QdrantCatalogStore,
    query_vectors: list[list[float]],
    search_params: Any,
    top_k: int = 10,
    warmup_count: int = 10,
    query_filter: Any | None = None,
) -> tuple[list[list[int]], dict[str, float]]:
    """Run warmup + timed `query_points()` calls and return retrieved point IDs + latency stats."""
    for q_vec in query_vectors[: min(warmup_count, len(query_vectors))]:
        store.client.query_points(
            collection_name=store.collection_name,
            query=q_vec,
            using="visual_emb",
            query_filter=query_filter,
            search_params=search_params,
            limit=top_k,
            with_payload=True,
        )

    retrieved_ids: list[list[int]] = []
    latencies_ms: list[float] = []
    for q_vec in query_vectors:
        t0 = time.perf_counter()
        resp = store.client.query_points(
            collection_name=store.collection_name,
            query=q_vec,
            using="visual_emb",
            query_filter=query_filter,
            search_params=search_params,
            limit=top_k,
            with_payload=True,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        retrieved_ids.append([int(pt.id) for pt in resp.points])

    return retrieved_ids, compute_latency_percentiles(latencies_ms)


def _measure_docker_qdrant_mem(container_name: str = "fashion-qdrant") -> dict[str, Any]:
    """Capture live Docker memory footprint via `docker stats --no-stream`."""
    try:
        proc = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}|{{.MemPerc}}", container_name],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = proc.stdout.strip().split("|")
            return {
                "container": container_name,
                "mem_usage": parts[0].strip(),
                "mem_perc": parts[1].strip() if len(parts) > 1 else None,
                "measured_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        return {"container": container_name, "error": proc.stderr.strip() or "no output"}
    except Exception as exc:
        return {"container": container_name, "error": str(exc)}


def verify_vertical_slice_fastapi(
    collection_name: str,
    split_parquet: Path,
    images_dir: Path,
    host: str = "localhost",
    port: int = 6333,
    allowed_article_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Run live end-to-end FastAPI TestClient verification across Text-only, Image-only, and Composed search."""
    from fastapi.testclient import TestClient

    from src.backend.main import app
    from src.backend.visual_service import VisualSearchRuntime

    runtime = VisualSearchRuntime(
        store=QdrantCatalogStore(host=host, port=port, collection_name=collection_name)
    )
    runtime.embedder.load()
    app.state.visual_service = runtime

    split_df = pd.read_parquet(split_parquet)
    val_df = split_df[(split_df["split"] == "val") & (split_df["has_image"] == True)].sort_values(
        "article_id", kind="mergesort"
    )
    if allowed_article_ids is not None:
        val_df = val_df[val_df["article_id"].isin(allowed_article_ids)]
        if val_df.empty:
            val_df = split_df[
                (split_df["has_image"] == True) & (split_df["article_id"].isin(allowed_article_ids))
            ].sort_values("article_id", kind="mergesort")

    sample_row: dict[str, Any] | None = None
    sample_img_path: Path | None = None
    for row in val_df.to_dict(orient="records"):
        cand_path = images_dir / str(row["image_rel_path"])
        if cand_path.exists():
            sample_row = row
            sample_img_path = cand_path
            break
    if sample_row is None or sample_img_path is None:
        raise FileNotFoundError("Could not find a valid val image on disk for vertical-slice verification.")

    img_bytes = sample_img_path.read_bytes()
    query_aid = str(sample_row["article_id"])
    query_det = str(sample_row["detector_class"])

    try:
        with TestClient(app) as client:
            health_resp = client.get("/health").json()
            ready_resp = client.get("/ready").json()

            # 1. Text-only
            r_text = client.post(
                "/api/v1/visual-search",
                data={"text_query": "black floral summer dress", "top_k": "5"},
            )
            r_text.raise_for_status()
            d_text = r_text.json()

            # 2. Image-only
            r_img = client.post(
                "/api/v1/visual-search",
                data={"top_k": "5"},
                files={"image": (sample_img_path.name, img_bytes, "image/jpeg")},
            )
            r_img.raise_for_status()
            d_img = r_img.json()

            # 3. Composed Image + Text + Filter
            r_comp = client.post(
                "/api/v1/visual-search",
                data={"text_query": "red", "alpha": "0.6", "detector_class": query_det, "top_k": "5"},
                files={"image": (sample_img_path.name, img_bytes, "image/jpeg")},
            )
            r_comp.raise_for_status()
            d_comp = r_comp.json()

        def _top3(res_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    "article_id": item["article_id"],
                    "prod_name": item["prod_name"],
                    "detector_class": item["detector_class"],
                    "visual_similarity": round(float(item["visual_similarity"]), 6),
                }
                for item in res_list[:3]
            ]

        img_top1 = d_img["results"][0] if d_img["results"] else None
        img_top1_exact = bool(
            img_top1 is not None
            and img_top1["article_id"] == query_aid
            and float(img_top1["visual_similarity"]) >= 0.99
        )
        comp_filter_ok = all(item["detector_class"] == query_det for item in d_comp["results"])

        return {
            "status": "PASS" if (ready_resp.get("ready") and img_top1_exact and comp_filter_ok) else "FAIL",
            "health": health_resp,
            "ready": ready_resp,
            "query_sample": {
                "article_id": query_aid,
                "prod_name": str(sample_row.get("prod_name") or ""),
                "detector_class": query_det,
                "image_rel_path": str(sample_row["image_rel_path"]),
            },
            "text_only": {
                "query": "black floral summer dress",
                "latency_ms": d_text["latency_ms"],
                "top3": _top3(d_text["results"]),
            },
            "image_only": {
                "top1_exact_match": img_top1_exact,
                "latency_ms": d_img["latency_ms"],
                "top3": _top3(d_img["results"]),
            },
            "composed_image_text_filtered": {
                "text_query": "red",
                "alpha": 0.6,
                "detector_class_filter": query_det,
                "all_results_match_filter": comp_filter_ok,
                "latency_ms": d_comp["latency_ms"],
                "top3": _top3(d_comp["results"]),
            },
        }
    finally:
        runtime.unload()


def run_index_and_benchmark(
    embeddings_parquet: str | None = None,
    split_parquet: str | None = None,
    images_dir: str | None = None,
    smoke_test: bool = False,
    limit: int | None = None,
    recreate: bool = False,
    batch_size: int = 500,
    num_queries: int = 300,
    skip_upsert: bool = False,
    keep_smoke_collection: bool = False,
    skip_vertical_slice: bool = False,
    collection_override: str | None = None,
    output_override: str | None = None,
    qdrant_host: str | None = None,
    qdrant_port: int | None = None,
) -> dict[str, Any]:
    """Execute full or smoke Qdrant indexing, FP32 vs INT8 benchmark, and FastAPI vertical slice check."""
    from qdrant_client.http import models as qmodels

    t_start = time.perf_counter()
    paths = get_paths_config()
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    active_encoder_key = str(model_cfg["cv"]["active_encoder"])
    active_spec = model_cfg["cv"]["zeroshot_candidates"][active_encoder_key]
    expected_encoder_id = str(active_spec["model_id"])
    expected_dim = int(active_spec["embed_dim"])
    two_tower_dim = int(model_cfg["recsys"]["two_tower"]["embed_dim"])

    if smoke_test:
        if limit is None:
            limit = 500
        if num_queries > 50:
            num_queries = 50
        recreate = True

    collection_name, out_path = resolve_qdrant_targets(
        paths,
        smoke_test=smoke_test,
        collection_override=collection_override,
        output_override=output_override,
    )

    emb_pq = Path(embeddings_parquet or paths["lakehouse"]["gold"]["visual_embeddings"])
    split_pq = Path(split_parquet or paths["splits"]["hm_product_split"])
    img_dir = Path(images_dir or paths["raw"]["images_dir"])
    silver_art_dir = Path(paths["lakehouse"]["silver"]["articles"])
    silver_tx_dir = Path(paths["lakehouse"]["silver"]["transactions"])

    if not emb_pq.exists():
        raise FileNotFoundError(f"Missing visual embeddings parquet: {emb_pq}")

    print(f"[TASK-CV-03] Reading & validating {emb_pq}...")
    emb_table = pq.read_table(emb_pq)
    if limit is not None and limit < emb_table.num_rows:
        emb_table = emb_table.slice(0, int(limit))

    article_ids, vectors, encoder_model_id = validate_visual_embeddings_table(
        emb_table,
        expected_dim=expected_dim,
        expected_encoder_id=expected_encoder_id,
        expected_count=None if (smoke_test or limit is not None) else 105099,
    )
    del emb_table
    n_points = len(article_ids)
    print(f"  -> Validated {n_points:,} vectors (dim={vectors.shape[1]}, encoder={encoder_model_id}).")

    print("[TASK-CV-03] Loading catalog metadata & lightweight reference prices...")
    meta_by_id = load_catalog_metadata(
        split_parquet=split_pq,
        silver_articles_dir=silver_art_dir,
        tx_delta_dir=silver_tx_dir,
        article_ids=article_ids,
    )
    missing_meta = [aid for aid in article_ids if aid not in meta_by_id]
    if missing_meta:
        raise ValueError(f"{len(missing_meta)} article_ids missing from {split_pq}: e.g. {missing_meta[:5]}")

    store = QdrantCatalogStore(
        host=qdrant_host,
        port=qdrant_port,
        collection_name=collection_name,
    )

    upsert_elapsed_sec = 0.0
    upsert_points_per_sec = 0.0
    if not skip_upsert:
        print(f"[TASK-CV-03] Ensuring Qdrant collection '{collection_name}' (recreate={recreate})...")
        store.ensure_collection(
            visual_dim=expected_dim,
            two_tower_dim=two_tower_dim,
            enable_int8_quantization=True,
            recreate=recreate,
        )

        print(f"[TASK-CV-03] Upserting {n_points:,} points in batches of {batch_size}...")
        t_up0 = time.perf_counter()
        for start in range(0, n_points, batch_size):
            end = min(n_points, start + batch_size)
            batch_points = []
            for idx in range(start, end):
                aid = article_ids[idx]
                m = meta_by_id[aid]
                payload = QdrantProductPayload(
                    article_id=aid,
                    product_code=m["product_code"],
                    prod_name=m["prod_name"],
                    detector_class=m["detector_class"],
                    product_type_name=m["product_type_name"],
                    product_group_name=m["product_group_name"],
                    colour_group_name=m["colour_group_name"],
                    graphical_appearance_name=m["graphical_appearance_name"],
                    index_group_name=m["index_group_name"],
                    price=m["price"],
                    image_rel_path=m["image_rel_path"],
                    encoder_model_id=encoder_model_id,
                )
                batch_points.append(
                    store.build_point_struct(payload=payload, visual_vec=vectors[idx].tolist())
                )
            store.upsert_batch(batch_points, wait=False)
            if (start // batch_size) % 25 == 0 or end == n_points:
                print(f"  -> Upserted {end:,}/{n_points:,} points...")

        print("[TASK-CV-03] Waiting for Qdrant HNSW + INT8 optimizer status == GREEN...")
        col_info = store.wait_for_green(timeout_sec=300.0, poll_interval_sec=1.0)
        upsert_elapsed_sec = round(time.perf_counter() - t_up0, 3)
        upsert_points_per_sec = round(n_points / max(1e-6, upsert_elapsed_sec), 2)
        print(
            f"  -> Collection '{collection_name}' GREEN: points={col_info.points_count}, "
            f"indexed={col_info.indexed_vectors_count}, elapsed={upsert_elapsed_sec}s ({upsert_points_per_sec} pts/s)."
        )
    else:
        col_info = store.wait_for_green(timeout_sec=60.0, poll_interval_sec=1.0)

    # Deterministic query selection from split == "val"
    val_indices = [i for i, aid in enumerate(article_ids) if meta_by_id[aid].get("split") == "val"]
    if not val_indices:
        val_indices = list(range(n_points))
    rng = np.random.default_rng(seed)
    q_count = min(int(num_queries), len(val_indices))
    chosen_indices = sorted(rng.choice(val_indices, size=q_count, replace=False).tolist())
    query_vectors = [vectors[i].tolist() for i in chosen_indices]
    query_article_ids = [article_ids[i] for i in chosen_indices]

    print(f"[TASK-CV-03] Benchmarking 4 Qdrant search modes on {q_count} deterministic val queries...")
    mode_specs = {
        "fp32_exact": qmodels.SearchParams(
            exact=True,
            quantization=qmodels.QuantizationSearchParams(ignore=True),
        ),
        "hnsw_fp32": qmodels.SearchParams(
            exact=False,
            quantization=qmodels.QuantizationSearchParams(ignore=True),
        ),
        "hnsw_int8_no_rescore": qmodels.SearchParams(
            exact=False,
            quantization=qmodels.QuantizationSearchParams(ignore=False, rescore=False),
        ),
        "hnsw_int8_rescore_2x": qmodels.SearchParams(
            exact=False,
            quantization=qmodels.QuantizationSearchParams(
                ignore=False, rescore=True, oversampling=2.0
            ),
        ),
    }

    exact_ids: list[list[int]] = []
    search_benchmarks: dict[str, Any] = {}
    for mode_name, sparams in mode_specs.items():
        res_ids, lat_stats = _run_qdrant_query_benchmark(
            store=store,
            query_vectors=query_vectors,
            search_params=sparams,
            top_k=10,
            warmup_count=10,
        )
        if mode_name == "fp32_exact":
            exact_ids = res_ids
            recall = 1.0
        else:
            recall = compute_recall_at_k(exact_ids, res_ids, k=10)
        search_benchmarks[mode_name] = {
            "recall_at_10": recall,
            **lat_stats,
        }
        print(
            f"  -> {mode_name}: Recall@10={recall:.4f}, "
            f"p50={lat_stats['p50_ms']} ms, p95={lat_stats['p95_ms']} ms, p99={lat_stats['p99_ms']} ms"
        )

    print("[TASK-CV-03] Benchmarking Filtered ANN (hnsw_int8_rescore_2x)...")
    prod_sparams = mode_specs["hnsw_int8_rescore_2x"]
    f1 = build_payload_filter(detector_class="top")
    f2 = build_payload_filter(detector_class="top", colour_group_name="Black")
    _, f1_stats = _run_qdrant_query_benchmark(
        store=store,
        query_vectors=query_vectors,
        search_params=prod_sparams,
        top_k=10,
        warmup_count=10,
        query_filter=f1,
    )
    _, f2_stats = _run_qdrant_query_benchmark(
        store=store,
        query_vectors=query_vectors,
        search_params=prod_sparams,
        top_k=10,
        warmup_count=10,
        query_filter=f2,
    )
    filtered_benchmarks = {
        "detector_class_top": f1_stats,
        "detector_class_top_and_colour_black": f2_stats,
    }
    print(f"  -> Filter(top): p50={f1_stats['p50_ms']} ms, p95={f1_stats['p95_ms']} ms")
    print(f"  -> Filter(top+Black): p50={f2_stats['p50_ms']} ms, p95={f2_stats['p95_ms']} ms")

    fp32_raw_mb = round((n_points * expected_dim * 4) / (1024.0 * 1024.0), 2)
    int8_raw_mb = round((n_points * expected_dim * 1) / (1024.0 * 1024.0), 2)
    docker_mem = _measure_docker_qdrant_mem()
    col_info_final = store.client.get_collection(collection_name)

    memory_stats = {
        "theoretical_fp32_vectors_mb": fp32_raw_mb,
        "theoretical_int8_vectors_mb": int8_raw_mb,
        "quantization_compression_ratio": 4.0,
        "qdrant_collection": {
            "points_count": int(getattr(col_info_final, "points_count", 0) or 0),
            "indexed_vectors_count": int(getattr(col_info_final, "indexed_vectors_count", 0) or 0),
            "segments_count": int(getattr(col_info_final, "segments_count", 0) or 0),
            "status": str(getattr(col_info_final, "status", "")).lower(),
        },
        "docker_stats": docker_mem,
    }

    vertical_slice_res: dict[str, Any] | None = None
    if not skip_vertical_slice:
        print(f"[TASK-CV-03] Verifying live FastAPI /api/v1/visual-search vertical slice against '{collection_name}'...")
        vertical_slice_res = verify_vertical_slice_fastapi(
            collection_name=collection_name,
            split_parquet=split_pq,
            images_dir=img_dir,
            host=store.host,
            port=store.port,
            allowed_article_ids=set(article_ids),
        )
        print(
            f"  -> Vertical slice status={vertical_slice_res['status']}, "
            f"img_top1_exact={vertical_slice_res['image_only']['top1_exact_match']}"
        )

    if smoke_test and not keep_smoke_collection:
        store.client.delete_collection(collection_name=collection_name)
        print(f"[TASK-CV-03] Cleaned up smoke collection '{collection_name}'.")

    report = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "collection_name": collection_name,
        "points_count": n_points,
        "encoder_model_id": encoder_model_id,
        "vector_dim": expected_dim,
        "num_queries": q_count,
        "sample_query_article_ids_head": query_article_ids[:5],
        "upsert_elapsed_sec": upsert_elapsed_sec,
        "upsert_points_per_sec": upsert_points_per_sec,
        "search_benchmarks": search_benchmarks,
        "filtered_benchmarks": filtered_benchmarks,
        "memory_stats": memory_stats,
        "vertical_slice_verification": vertical_slice_res,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"[TASK-CV-03] Benchmark report written to {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Index H&M visual embeddings into Qdrant & benchmark INT8.")
    parser.add_argument("--embeddings-parquet", type=str, default=None)
    parser.add_argument("--split-parquet", type=str, default=None)
    parser.add_argument("--images-dir", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--num-queries", type=int, default=300)
    parser.add_argument("--skip-upsert", action="store_true")
    parser.add_argument("--keep-smoke-collection", action="store_true")
    parser.add_argument("--skip-vertical-slice", action="store_true")
    parser.add_argument("--collection", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--qdrant-host", type=str, default=None)
    parser.add_argument("--qdrant-port", type=int, default=None)
    args = parser.parse_args()

    run_index_and_benchmark(
        embeddings_parquet=args.embeddings_parquet,
        split_parquet=args.split_parquet,
        images_dir=args.images_dir,
        smoke_test=args.smoke_test,
        limit=args.limit,
        recreate=args.recreate,
        batch_size=args.batch_size,
        num_queries=args.num_queries,
        skip_upsert=args.skip_upsert,
        keep_smoke_collection=args.keep_smoke_collection,
        skip_vertical_slice=args.skip_vertical_slice,
        collection_override=args.collection,
        output_override=args.output,
        qdrant_host=args.qdrant_host,
        qdrant_port=args.qdrant_port,
    )


if __name__ == "__main__":
    main()
