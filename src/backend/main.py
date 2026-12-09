"""FastAPI Full Serving Engine & E-Commerce ACID OLTP API (`WP-6` Batch 6A).

Run locally (always use `--workers 1` to avoid duplicating model RAM/VRAM):
    uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --workers 1
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.backend.catalog_store import CatalogMemoryStore
from src.backend.db_postgres import PostgresOLTPStore
from src.backend.event_service import EventStreamingService
from src.backend.oltp_router import router as oltp_router
from src.backend.outfit_service import OutfitService
from src.backend.recsys_service import HybridRecSysService
from src.backend.visual_service import VisualSearchRuntime
from src.contracts.schemas import (
    VALID_DETECTOR_CLASSES,
    FashionEvent,
    RecommendationResponse,
    ScoredProductItem,
    VisualSearchResponse,
)
from src.utils.config import PROJECT_ROOT, get_paths_config
from src.utils.id_utils import normalize_article_id, validate_customer_id

API_VERSION = "1.0.0"


def _load_dotenv_if_present() -> None:
    """Load simple KEY=VALUE entries from repo `.env` without overriding explicit process env vars."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


_load_dotenv_if_present()


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    # Mandatory Windows CUDA/cuDNN DLL guard: import torch BEFORE any ONNX Runtime initialization.
    try:
        import torch as _torch  # noqa: F401
    except Exception:
        pass

    skip_models = os.getenv("SKIP_MODEL_LOAD", "0") == "1"
    eager_models = os.getenv("EAGER_MODEL_LOAD", "0") == "1"

    # 1. CatalogMemoryStore (< 45 MB RAM)
    if not hasattr(app_instance.state, "catalog_store") or app_instance.state.catalog_store is None:
        catalog = CatalogMemoryStore()
        if not skip_models and catalog.item_features_path.exists():
            try:
                catalog.load()
            except Exception:
                pass
        app_instance.state.catalog_store = catalog

    # 2. EventStreamingService (Redis + Kafka)
    if not hasattr(app_instance.state, "event_service") or app_instance.state.event_service is None:
        app_instance.state.event_service = EventStreamingService(
            enable_lazy_connect=not skip_models
        )

    # 3. HybridRecSysService (Two-Tower ONNX CPU + LightGBM L4 + Redis)
    if not hasattr(app_instance.state, "recsys_service") or app_instance.state.recsys_service is None:
        recsys = HybridRecSysService(
            catalog_store=app_instance.state.catalog_store,
            enable_lazy_redis=not skip_models,
        )
        if not skip_models and eager_models:
            recsys.get_two_tower_runner()
            recsys.get_lgbm_ranker()
        app_instance.state.recsys_service = recsys

    # 4. OutfitService
    if not hasattr(app_instance.state, "outfit_service") or app_instance.state.outfit_service is None:
        app_instance.state.outfit_service = OutfitService(
            catalog_store=app_instance.state.catalog_store,
            enable_lazy_redis=not skip_models,
        )

    # 5. VisualSearchRuntime (Full 3-Stage CV + beta=0.01 Personalization)
    if not hasattr(app_instance.state, "visual_service") or app_instance.state.visual_service is None:
        runtime = VisualSearchRuntime(
            recsys_service=app_instance.state.recsys_service,
            catalog_store=app_instance.state.catalog_store,
            full_mode=True,
        )
        if not skip_models and eager_models:
            runtime.load()
        app_instance.state.visual_service = runtime

    # 6. PostgresOLTPStore (ACID OLTP)
    if not hasattr(app_instance.state, "pg_db") or app_instance.state.pg_db is None:
        app_instance.state.pg_db = PostgresOLTPStore()

    try:
        yield
    finally:
        for attr, method in (
            ("visual_service", "unload"),
            ("recsys_service", "unload"),
            ("outfit_service", "close"),
            ("event_service", "close"),
        ):
            svc = getattr(app_instance.state, attr, None)
            if svc is not None and hasattr(svc, method):
                try:
                    getattr(svc, method)()
                except Exception:
                    pass


app = FastAPI(
    title="Fashion Lakehouse Multimodal Search & Recommendation API",
    version=API_VERSION,
    description=(
        "Unified Production Serving Layer for 3-Stage Visual Search, Real-Time Hybrid Recommendations (L4), "
        "Smart Outfit Completion, Streaming Telemetry, and ACID E-Commerce OLTP."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(oltp_router)


def get_catalog_store(request: Request) -> CatalogMemoryStore:
    store = getattr(request.app.state, "catalog_store", None)
    if store is None:
        store = CatalogMemoryStore()
        if os.getenv("SKIP_MODEL_LOAD", "0") != "1" and store.item_features_path.exists():
            try:
                store.load()
            except Exception:
                pass
        request.app.state.catalog_store = store
    return store


def get_visual_service(request: Request) -> VisualSearchRuntime:
    """Resolve `VisualSearchRuntime` from `app.state` (supports test injection)."""
    svc = getattr(request.app.state, "visual_service", None)
    if svc is None:
        svc = VisualSearchRuntime(
            recsys_service=getattr(request.app.state, "recsys_service", None),
            catalog_store=getattr(request.app.state, "catalog_store", None),
            full_mode=True,
        )
        request.app.state.visual_service = svc
    return svc


def get_recsys_service(request: Request) -> HybridRecSysService:
    svc = getattr(request.app.state, "recsys_service", None)
    if svc is None:
        svc = HybridRecSysService(catalog_store=get_catalog_store(request))
        request.app.state.recsys_service = svc
    return svc


def get_outfit_service(request: Request) -> OutfitService:
    svc = getattr(request.app.state, "outfit_service", None)
    if svc is None:
        svc = OutfitService(catalog_store=get_catalog_store(request))
        request.app.state.outfit_service = svc
    return svc


def get_event_service(request: Request) -> EventStreamingService:
    svc = getattr(request.app.state, "event_service", None)
    if svc is None:
        svc = EventStreamingService()
        request.app.state.event_service = svc
    return svc


def get_pg_db(request: Request) -> PostgresOLTPStore:
    db = getattr(request.app.state, "pg_db", None)
    if db is None:
        db = PostgresOLTPStore()
        request.app.state.pg_db = db
    return db


@app.get("/health")
def health_check(request: Request) -> dict[str, Any]:
    """Liveness check: confirms FastAPI process is alive and contracts are loaded."""
    vis_svc = getattr(request.app.state, "visual_service", None)
    is_legacy_slice = bool(getattr(vis_svc, "vertical_slice_compat", False))
    return {
        "status": "alive",
        "version": API_VERSION,
        "mode": "vertical_slice_cv" if is_legacy_slice else "production_serving",
    }


@app.get("/ready")
def readiness_check(request: Request) -> dict[str, Any]:
    """Readiness check: pings PostgreSQL, Qdrant, Redis, Kafka and reports model/catalog status."""
    vis_svc = get_visual_service(request)
    catalog = get_catalog_store(request)
    recsys_svc = get_recsys_service(request)
    event_svc = get_event_service(request)
    pg_db = get_pg_db(request)

    qdrant_status = vis_svc.check_qdrant_ready()
    encoder_status = vis_svc.get_encoder_status()
    vis_models = vis_svc.get_models_status()
    rec_models = recsys_svc.get_model_status()

    is_legacy_slice = bool(getattr(vis_svc, "vertical_slice_compat", False))
    if is_legacy_slice:
        pg_status: dict[str, Any] = {"status": "degraded", "detail": "vertical_slice_compat"}
        redis_status: dict[str, Any] = {"status": "degraded", "detail": "vertical_slice_compat"}
        kafka_status: dict[str, Any] = {"status": "degraded", "detail": "vertical_slice_compat"}
    else:
        pg_status = pg_db.check_ready()
        redis_status = event_svc.check_redis_ready()
        kafka_status = event_svc.check_kafka_ready()

    models_status = {
        "yolo": vis_models["yolo"],
        "visual_encoder": vis_models["visual_encoder"],
        "attr_metric_head": vis_models["attr_metric_head"],
        "two_tower_user": rec_models["two_tower_user"],
        "lgbm_ranker": rec_models["lgbm_ranker"],
        "catalog_items_count": int(catalog.num_items),
    }

    qdrant_ok = qdrant_status.get("status") == "ok"
    catalog_ok = bool(catalog.is_loaded)
    is_ready = qdrant_ok if is_legacy_slice else (qdrant_ok and catalog_ok)

    return {
        "ready": is_ready,
        "version": API_VERSION,
        "dependencies": {
            "postgres": pg_status,
            "qdrant": qdrant_status,
            "redis": redis_status,
            "kafka": kafka_status,
            "visual_encoder": encoder_status,
            "models": models_status,
        },
    }


@app.get("/api/v1/images/{rel_path:path}")
def serve_catalog_image(rel_path: str) -> FileResponse:
    """Safely serve H&M product images from `data/raw/hm/images/` with strict path-traversal protection."""
    clean_rel = rel_path.strip().lstrip("/\\")
    if not clean_rel or ".." in Path(clean_rel).parts or "\\" in clean_rel and ".." in clean_rel:
        raise HTTPException(status_code=400, detail="Invalid image path.")

    images_root_cfg = get_paths_config()["raw"]["images_dir"]
    images_root = Path(images_root_cfg)
    if not images_root.is_absolute():
        images_root = (PROJECT_ROOT / images_root).resolve()
    else:
        images_root = images_root.resolve()

    target = (images_root / clean_rel).resolve()
    try:
        target.relative_to(images_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Path traversal is not allowed.") from exc

    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Image '{clean_rel}' not found.")

    suffix = target.suffix.lower()
    media_type = "image/png" if suffix == ".png" else ("image/webp" if suffix == ".webp" else "image/jpeg")
    return FileResponse(path=str(target), media_type=media_type)


@app.post("/api/v1/visual-search", response_model=VisualSearchResponse)
async def visual_search_endpoint(
    request: Request,
    image: UploadFile | None = File(None),
    text_query: str | None = Form(None),
    alpha: float = Form(0.75),
    detector_class: str | None = Form(None),
    colour_group_name: str | None = Form(None),
    customer_id: str | None = Form(None),
    top_k: int = Form(12),
    box_id: int | None = Form(None),
    enable_detection: bool = Form(True),
    enable_stage35: bool = Form(True),
    enable_personalization: bool = Form(True),
    beta: float | None = Form(None),
) -> VisualSearchResponse:
    """Full 3-Stage Multimodal Visual Search (YOLO11m + FashionSigLIP + Stage 2.5/3.5 + beta=0.01)."""
    if not (0.0 <= alpha <= 1.0):
        raise HTTPException(status_code=422, detail=f"alpha must be in [0.0, 1.0], got {alpha}.")
    if not (1 <= top_k <= 50):
        raise HTTPException(status_code=422, detail=f"top_k must be in [1, 50], got {top_k}.")
    if beta is not None and not (0.0 <= beta <= 1.0):
        raise HTTPException(status_code=422, detail=f"beta must be in [0.0, 1.0], got {beta}.")

    clean_detector = detector_class.strip() if detector_class and detector_class.strip() else None
    if clean_detector is not None and clean_detector not in VALID_DETECTOR_CLASSES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid detector_class '{clean_detector}': must be one of {sorted(VALID_DETECTOR_CLASSES)}.",
        )

    clean_colour = colour_group_name.strip() if colour_group_name and colour_group_name.strip() else None
    clean_customer: str | None = None
    if customer_id is not None and customer_id.strip():
        try:
            clean_customer = validate_customer_id(customer_id, allow_demo_id=True)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    image_bytes: bytes | None = None
    if image is not None:
        raw = await image.read()
        if raw:
            image_bytes = raw

    clean_text = text_query.strip() if text_query and text_query.strip() else None
    if image_bytes is None and clean_text is None:
        raise HTTPException(
            status_code=400,
            detail="Request must include either an uploaded 'image' file or a non-empty 'text_query'.",
        )

    svc = get_visual_service(request)
    try:
        return svc.search(
            image_bytes=image_bytes,
            text_query=clean_text,
            alpha=float(alpha),
            detector_class=clean_detector,
            colour_group_name=clean_colour,
            customer_id=clean_customer,
            top_k=int(top_k),
            box_id=box_id,
            enable_detection=bool(enable_detection),
            enable_stage35=bool(enable_stage35),
            enable_personalization=bool(enable_personalization),
            beta=beta,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Visual search failed: {exc}") from exc


@app.get("/api/v1/recommend/{customer_id}", response_model=RecommendationResponse)
def recommend_for_customer(
    customer_id: str,
    request: Request,
    top_k: int = Query(default=12, ge=1, le=100),
    age_bucket: str | None = Query(default=None),
    exclude_purchased: bool = Query(default=False),
    demote_purchased: bool = Query(default=False),
    user_id: str | None = Query(default=None),
) -> RecommendationResponse:
    """Personalized Home Feed blending Redis Session, Two-Tower ONNX, Trending 15m, and LightGBM L4."""
    try:
        clean_cid = validate_customer_id(customer_id, allow_demo_id=True)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    purchased_ids: set[str] | None = None
    if (exclude_purchased or demote_purchased) and user_id and user_id.strip():
        pg_db = get_pg_db(request)
        if hasattr(pg_db, "get_purchased_article_ids"):
            try:
                purchased_ids = pg_db.get_purchased_article_ids(user_id.strip())
            except Exception:
                purchased_ids = None

    svc = get_recsys_service(request)
    if purchased_ids:
        return svc.recommend(
            customer_id=clean_cid,
            top_k=top_k,
            age_bucket=age_bucket,
            exclude_article_ids=purchased_ids if exclude_purchased else None,
            demote_article_ids=purchased_ids if (demote_purchased and not exclude_purchased) else None,
        )
    return svc.recommend(customer_id=clean_cid, top_k=top_k, age_bucket=age_bucket)


@app.get("/api/v1/outfit/{article_id}", response_model=list[ScoredProductItem])
def recommend_outfit(
    article_id: str,
    request: Request,
    top_k: int = Query(default=6, ge=1, le=20),
) -> list[ScoredProductItem]:
    """Complete-the-Look cross-category outfit recommendation (`cooc_outfit` + rule/Two-Tower fallback)."""
    try:
        norm_aid = normalize_article_id(article_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    svc = get_outfit_service(request)
    try:
        return svc.recommend_outfit(article_id=norm_aid, top_k=top_k)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v1/events")
def record_user_event(event: FashionEvent, request: Request) -> dict[str, Any]:
    """Persist interaction event idempotently to Redis fast-path and publish to Kafka `fashion-events`."""
    svc = get_event_service(request)
    return svc.record_event(event)


@app.get("/api/v1/metrics/streaming")
def get_streaming_metrics_endpoint(request: Request) -> dict[str, Any]:
    """Return live streaming KPIs and Top-15 `trend:15m` from Redis for Streamlit Tab 3."""
    svc = get_event_service(request)
    catalog = get_catalog_store(request)
    return svc.get_streaming_metrics(catalog_store=catalog, top_k=15)


_SAMPLE_PHOTOS_DIR = (PROJECT_ROOT / "data" / "splits" / "fashionpedia_yolo_val" / "images" / "val").resolve()
_FRONTEND_WEB_DIR = (PROJECT_ROOT / "src" / "frontend_web").resolve()
_ALLOWED_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp"})


@app.get("/api/v1/sample-photos")
def list_sample_photos(limit: int = Query(default=8, ge=1, le=24)) -> dict[str, Any]:
    """Return curated local street-style sample photos for quick visual search demo."""
    if not _SAMPLE_PHOTOS_DIR.exists():
        return {"items": []}
    files = sorted(
        p for p in _SAMPLE_PHOTOS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in _ALLOWED_IMAGE_EXTS
    )[: int(limit)]
    return {
        "items": [
            {
                "filename": p.name,
                "url": f"/api/v1/sample-photos/{p.name}",
            }
            for p in files
        ]
    }


@app.get("/api/v1/sample-photos/{filename}")
def serve_sample_photo(filename: str) -> FileResponse:
    """Safely serve a street-style sample photo from Fashionpedia val directory."""
    clean = Path(filename).name
    if not clean or clean != filename or Path(clean).suffix.lower() not in _ALLOWED_IMAGE_EXTS:
        raise HTTPException(status_code=400, detail="Invalid sample photo filename.")
    target = (_SAMPLE_PHOTOS_DIR / clean).resolve()
    try:
        target.relative_to(_SAMPLE_PHOTOS_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Path traversal is not allowed.") from exc
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Sample photo '{clean}' not found.")
    suffix = target.suffix.lower()
    media_type = "image/png" if suffix == ".png" else ("image/webp" if suffix == ".webp" else "image/jpeg")
    return FileResponse(path=str(target), media_type=media_type)


if _FRONTEND_WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_FRONTEND_WEB_DIR)), name="frontend_web_static")


@app.get("/", include_in_schema=False)
def serve_web_storefront() -> FileResponse:
    """Serve the minimalist HTML/CSS/JS Fashion Storefront SPA."""
    index_path = _FRONTEND_WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web storefront is not installed.")
    return FileResponse(
        path=str(index_path),
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )
