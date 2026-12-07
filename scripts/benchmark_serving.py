"""Serving Latency, VRAM & RAM Benchmark Script for FastAPI Full Serving Engine (`TASK-SRV-01`).

Usage:
    python scripts/benchmark_serving.py [--smoke-test] [--num-requests 30] [--output reports/tables/serving_latency.json]

Measures warm-up (3 runs) + N timed runs (`mean / p50 / p95` ms) for all 4 AI endpoints:
- POST /api/v1/visual-search
- GET  /api/v1/recommend/{customer_id}
- GET  /api/v1/outfit/{article_id}
- POST /api/v1/events
along with Peak GPU VRAM (`torch.cuda.max_memory_allocated` & `nvidia-smi`) and Process RAM RSS (`psutil`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any
import uuid

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import get_paths_config
from src.utils.seed import seed_everything


def resolve_benchmark_output_path(
    smoke_test: bool = False,
    output_override: str | None = None,
) -> Path:
    """Resolve output JSON path with strict `--smoke-test` isolation (Finding A03)."""
    paths = get_paths_config()
    prod_out = (REPO_ROOT / paths["reports"]["tables_dir"] / "serving_latency.json").resolve()
    smoke_base = REPO_ROOT / paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke")
    default_smoke = (smoke_base / "reports" / "serving_latency_smoke.json").resolve()

    if not smoke_test:
        if output_override:
            p = Path(output_override)
            return p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()
        return prod_out

    if output_override:
        p = Path(output_override)
        cand = p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()
        if cand == prod_out:
            raise ValueError(
                "Safety violation (A03): --smoke-test output cannot overwrite production reports/tables/serving_latency.json."
            )
        return cand
    return default_smoke


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _query_nvidia_smi_vram_mb() -> tuple[str | None, float | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None, None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        gpu_name = parts[0] if len(parts) >= 1 else None
        mem_mb = float(parts[1]) if len(parts) >= 2 else None
        return gpu_name, mem_mb
    except Exception:
        return None, None


def _get_process_rss_mb() -> float:
    try:
        import psutil

        return round(float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def _make_sample_jpeg_bytes(seed: int = 42) -> bytes:
    """Load a real H&M image if present on disk, otherwise generate a deterministic 256x256 RGB JPEG."""
    images_dir = REPO_ROOT / get_paths_config()["raw"]["images_dir"]
    if images_dir.exists():
        for jpg in images_dir.rglob("*.jpg"):
            return jpg.read_bytes()
    rng = np.random.default_rng(seed)
    arr = rng.integers(40, 220, size=(256, 256, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _detect_hardware_info() -> dict[str, Any]:
    gpu_name, smi_vram = _query_nvidia_smi_vram_mb()
    cuda_available = False
    device = "cpu"
    torch_gpu_name: str | None = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available and os.getenv("VISION_DEVICE", "cuda").strip().lower() != "cpu":
            device = "cuda"
            torch_gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    resolved_gpu = torch_gpu_name or gpu_name
    if device == "cuda" and resolved_gpu:
        hw_profile = resolved_gpu
    elif resolved_gpu:
        hw_profile = f"dev_cpu ({resolved_gpu} present)"
    else:
        hw_profile = "dev_cpu"

    return {
        "hardware_profile": hw_profile,
        "device": device,
        "cuda_available": cuda_available,
        "gpu_name": resolved_gpu,
        "cpu_cores": os.cpu_count(),
        "platform": platform.platform(),
        "nvidia_smi_initial_vram_mb": smi_vram,
    }


def _configure_smoke_mocks(app_instance: Any) -> None:
    """Attach lightweight offline mock services for `--smoke-test` without Docker/GPU."""
    import pandas as pd

    from src.backend.catalog_store import CatalogMemoryStore
    from src.backend.event_service import EventStreamingService
    from src.backend.outfit_service import OutfitService
    from src.backend.recsys_service import HybridRecSysService
    from src.backend.visual_service import VisualSearchRuntime
    from src.contracts.schemas import BoundingBoxDetection, ScoredProductItem

    df = pd.DataFrame(
        [
            {
                "article_id": "0108775015",
                "prod_name": "Strap top",
                "product_type_no": 253,
                "product_type_name": "Vest top",
                "colour_group_code": 9,
                "colour_group_name": "Black",
                "graphical_appearance_name": "Solid",
                "index_group_no": 1,
                "index_group_name": "Ladieswear",
                "garment_group_no": 1002,
                "detector_class": "top",
                "detail_desc": "Jersey top with narrow straps",
                "image_rel_path": "010/0108775015.jpg",
                "item_price": 0.0169,
                "item_sales_1w": 120,
                "item_sales_4w": 450,
                "item_trend_ratio": 1.06,
            },
            {
                "article_id": "0706016001",
                "prod_name": "Jade HW Skinny Denim TRS",
                "product_type_no": 272,
                "product_type_name": "Trousers",
                "colour_group_code": 9,
                "colour_group_name": "Black",
                "graphical_appearance_name": "Solid",
                "index_group_no": 2,
                "index_group_name": "Divided",
                "garment_group_no": 1009,
                "detector_class": "pants",
                "detail_desc": "High-waisted skinny denim trousers",
                "image_rel_path": "070/0706016001.jpg",
                "item_price": 0.0338,
                "item_sales_1w": 200,
                "item_sales_4w": 800,
                "item_trend_ratio": 1.0,
            },
            {
                "article_id": "0372860001",
                "prod_name": "7p Basic Sneaker",
                "product_type_no": 94,
                "product_type_name": "Sneakers",
                "colour_group_code": 10,
                "colour_group_name": "White",
                "graphical_appearance_name": "Solid",
                "index_group_no": 1,
                "index_group_name": "Ladieswear",
                "garment_group_no": 1020,
                "detector_class": "shoe",
                "detail_desc": "Clean white sneaker",
                "image_rel_path": "037/0372860001.jpg",
                "item_price": 0.042,
                "item_sales_1w": 90,
                "item_sales_4w": 300,
                "item_trend_ratio": 1.18,
            },
        ]
    )
    rng = np.random.default_rng(42)
    tt_mat = rng.standard_normal((len(df), 64)).astype(np.float32)
    tt_mat /= np.linalg.norm(tt_mat, axis=1, keepdims=True)
    catalog = CatalogMemoryStore().load_from_memory(df, df["article_id"].tolist(), tt_mat)

    class _MockDetector:
        weights_path = "models/yolo11m_fashion_best.pt"
        device = "cpu"
        _model = object()

        def detect(self, image: Image.Image) -> list[BoundingBoxDetection]:
            return [
                BoundingBoxDetection(
                    box_id=0, detector_class="top", confidence=0.92, bbox_xyxy=(10.0, 10.0, 200.0, 200.0)
                )
            ]

    class _MockEmbedder:
        model_id = "Marqo/marqo-fashionSigLIP"
        device = "cpu"
        _model = object()

        def encode_images(self, images: list[Image.Image]) -> np.ndarray:
            v = np.zeros((len(images), 768), dtype=np.float32)
            v[:, 0] = 1.0
            return v

        def encode_texts(self, texts: list[str]) -> np.ndarray:
            v = np.zeros((len(texts), 768), dtype=np.float32)
            v[:, 1] = 1.0
            return v

    class _MockQdrantStore:
        collection_name = "hm_products_smoke"

        def search_visual_with_vectors(self, query_vector: Any, top_k: int = 50, **kwargs: Any):
            items = [
                ScoredProductItem(
                    article_id="0108775015",
                    prod_name="Strap top",
                    product_type_name="Vest top",
                    colour_group_name="Black",
                    detector_class="top",
                    price=0.0169,
                    image_rel_path="010/0108775015.jpg",
                    final_score=0.95,
                    visual_similarity=0.95,
                    candidate_sources=["qdrant_visual_search"],
                    graphical_appearance_name="Solid",
                    index_group_name="Ladieswear",
                )
            ]
            vecs = np.zeros((1, 768), dtype=np.float32)
            vecs[0, 0] = 1.0
            return items, vecs

        def search_visual(self, query_vector: Any, top_k: int = 12, **kwargs: Any):
            return self.search_visual_with_vectors(query_vector, top_k=top_k)[0]

    app_instance.state.catalog_store = catalog
    app_instance.state.event_service = EventStreamingService(enable_lazy_connect=False)
    app_instance.state.recsys_service = HybridRecSysService(
        catalog_store=catalog, enable_lazy_redis=False
    )
    app_instance.state.outfit_service = OutfitService(
        catalog_store=catalog, enable_lazy_redis=False
    )
    app_instance.state.visual_service = VisualSearchRuntime(
        store=_MockQdrantStore(),
        embedder=_MockEmbedder(),
        detector=_MockDetector(),
        recsys_service=app_instance.state.recsys_service,
        catalog_store=catalog,
        full_mode=True,
        device="cpu",
    )


def run_benchmark(
    num_requests: int = 30,
    warmup: int = 3,
    smoke_test: bool = False,
    output_override: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    seed_everything(seed)
    out_path = resolve_benchmark_output_path(smoke_test=smoke_test, output_override=output_override)
    hw_info = _detect_hardware_info()

    # Windows CUDA DLL hygiene: import torch before loading FastAPI / ONNX sessions
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    from fastapi.testclient import TestClient

    from src.backend.main import app

    prev_skip_model_load = os.environ.get("SKIP_MODEL_LOAD")
    if smoke_test:
        os.environ["SKIP_MODEL_LOAD"] = "1"
        _configure_smoke_mocks(app)
        eff_requests = min(int(num_requests), 5)
        eff_warmup = min(int(warmup), 1)
    else:
        eff_requests = max(1, int(num_requests))
        eff_warmup = max(1, int(warmup))
        # Reset any stale state from prior in-process runs
        for attr in ("catalog_store", "visual_service", "recsys_service", "outfit_service", "event_service", "pg_db"):
            if hasattr(app.state, attr):
                setattr(app.state, attr, None)

    sample_jpg = _make_sample_jpeg_bytes(seed=seed)
    sample_customer_id = "demo_bench000001"
    sample_article_id = "0108775015"

    endpoints_report: dict[str, Any] = {}
    peak_torch_vram_mb = 0.0
    smi_peak_vram_mb: float | None = None
    process_rss_mb = 0.0

    try:
        with TestClient(app) as client:
            # Pick a valid article_id from loaded catalog if available
            cat = getattr(app.state, "catalog_store", None)
            if cat is not None and cat.is_loaded:
                pop = cat.get_top_popular(1)
                if pop:
                    sample_article_id = pop[0]

            def _call_visual() -> int:
                r = client.post(
                    "/api/v1/visual-search",
                    data={"top_k": "12", "customer_id": sample_customer_id},
                    files={"image": ("query.jpg", sample_jpg, "image/jpeg")},
                )
                return int(r.status_code)

            def _call_recommend() -> int:
                r = client.get(f"/api/v1/recommend/{sample_customer_id}", params={"top_k": 12})
                return int(r.status_code)

            def _call_outfit() -> int:
                r = client.get(f"/api/v1/outfit/{sample_article_id}", params={"top_k": 6})
                return int(r.status_code)

            def _call_events() -> int:
                now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                r = client.post(
                    "/api/v1/events",
                    json={
                        "event_id": str(uuid.uuid4()),
                        "event_time": now_iso,
                        "ingest_time": now_iso,
                        "customer_id": sample_customer_id,
                        "article_id": sample_article_id,
                        "event_type": "click",
                        "source": "ui",
                        "price": 0.0169,
                        "sales_channel_id": 2,
                        "original_t_dat": None,
                        "dwell_time_ms": 3200,
                    },
                )
                return int(r.status_code)

            benchmark_targets = [
                ("visual_search", "POST /api/v1/visual-search", _call_visual),
                ("recommend", f"GET /api/v1/recommend/{{customer_id}}", _call_recommend),
                ("outfit", f"GET /api/v1/outfit/{{article_id}}", _call_outfit),
                ("events", "POST /api/v1/events", _call_events),
            ]

            for key, label, fn in benchmark_targets:
                for _ in range(eff_warmup):
                    fn()

                latencies: list[float] = []
                statuses: dict[str, int] = {}
                for _ in range(eff_requests):
                    t0 = time.perf_counter()
                    code = fn()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    latencies.append(elapsed_ms)
                    k_code = str(code)
                    statuses[k_code] = statuses.get(k_code, 0) + 1

                endpoints_report[key] = {
                    "endpoint": label,
                    "num_requests": eff_requests,
                    "warmup_requests": eff_warmup,
                    "status_codes": statuses,
                    **compute_latency_stats(latencies),
                }

            ready_snapshot = client.get("/ready").json()

            # Measure live VRAM and RSS while all models are still loaded in-process
            try:
                import torch

                if torch.cuda.is_available():
                    peak_torch_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
            except Exception:
                pass
            _, smi_peak_vram_mb = _query_nvidia_smi_vram_mb()
            process_rss_mb = _get_process_rss_mb()
    finally:
        if smoke_test:
            if prev_skip_model_load is None:
                os.environ.pop("SKIP_MODEL_LOAD", None)
            else:
                os.environ["SKIP_MODEL_LOAD"] = prev_skip_model_load

    result = {
        "task": "TASK-SRV-01",
        "smoke_test": bool(smoke_test),
        "seed": int(seed),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware_profile": hw_info["hardware_profile"],
        "device": hw_info["device"],
        "hardware": hw_info,
        "memory": {
            "peak_torch_vram_mb": peak_torch_vram_mb,
            "nvidia_smi_vram_mb": smi_peak_vram_mb,
            "process_rss_mb": process_rss_mb,
        },
        "readiness_snapshot": ready_snapshot,
        "endpoints": endpoints_report,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark FastAPI Serving Latency, VRAM & RAM.")
    parser.add_argument("--smoke-test", action="store_true", help="Run isolated offline smoke benchmark.")
    parser.add_argument("--num-requests", type=int, default=30, help="Timed requests per endpoint.")
    parser.add_argument("--warmup", type=int, default=3, help="Warm-up requests per endpoint.")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path override.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = run_benchmark(
        num_requests=args.num_requests,
        warmup=args.warmup,
        smoke_test=args.smoke_test,
        output_override=args.output,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
