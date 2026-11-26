"""FastAPI Serving Engine enforcing `docs/DATA_CONTRACTS.md` (Section 7).

Run locally:
    uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
import time
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile

from src.backend.visual_service import VisualSearchRuntime
from src.contracts.schemas import (
    VALID_DETECTOR_CLASSES,
    FashionEvent,
    RecommendationResponse,
    ScoredProductItem,
    VisualSearchResponse,
)
from src.utils.id_utils import normalize_article_id, validate_customer_id

API_VERSION = "0.4.0"


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    if not hasattr(app_instance.state, "visual_service") or app_instance.state.visual_service is None:
        runtime = VisualSearchRuntime()
        if os.getenv("SKIP_MODEL_LOAD", "0") != "1" and os.getenv("EAGER_MODEL_LOAD", "0") == "1":
            runtime.embedder.load()
        app_instance.state.visual_service = runtime
    try:
        yield
    finally:
        svc = getattr(app_instance.state, "visual_service", None)
        if svc is not None and hasattr(svc, "unload"):
            svc.unload()


app = FastAPI(
    title="Fashion Lakehouse Multimodal Search & Recommendation API",
    version=API_VERSION,
    description="Unified Serving Layer for Visual Search, Real-Time Hybrid Recommendations, and Outfit Completion.",
    lifespan=lifespan,
)


def get_visual_service(request: Request) -> VisualSearchRuntime:
    """Resolve `VisualSearchRuntime` from `app.state` (supports test injection)."""
    svc = getattr(request.app.state, "visual_service", None)
    if svc is None:
        svc = VisualSearchRuntime()
        request.app.state.visual_service = svc
    return svc


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Liveness check: confirms the FastAPI process is alive and contracts are loaded (Finding A20)."""
    return {
        "status": "alive",
        "version": API_VERSION,
        "mode": "vertical_slice_cv",
    }


@app.get("/ready")
def readiness_check(request: Request) -> dict[str, Any]:
    """Readiness check: reports live Qdrant & visual encoder status plus deferred WP-5/6 services."""
    svc = get_visual_service(request)
    qdrant_status = svc.check_qdrant_ready()
    encoder_status = svc.get_encoder_status()
    is_ready = qdrant_status.get("status") == "ok"
    return {
        "ready": is_ready,
        "version": API_VERSION,
        "dependencies": {
            "qdrant": qdrant_status,
            "visual_encoder": encoder_status,
            "postgres": "deferred_wp6",
            "redis": "deferred_wp5",
            "kafka": "deferred_wp5",
        },
    }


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
) -> VisualSearchResponse:
    """Visual + Composed Multimodal Search backed by `fashion_siglip` and Qdrant `hm_products`."""
    if not (0.0 <= alpha <= 1.0):
        raise HTTPException(status_code=422, detail=f"alpha must be in [0.0, 1.0], got {alpha}.")
    if not (1 <= top_k <= 50):
        raise HTTPException(status_code=422, detail=f"top_k must be in [1, 50], got {top_k}.")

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
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Visual search failed: {exc}") from exc


@app.get("/api/v1/recommend/{customer_id}", response_model=RecommendationResponse)
def recommend_for_customer(customer_id: str, top_k: int = 12) -> RecommendationResponse:
    """Personalized Home Feed blending Batch candidates, Real-time Session Two-Tower, and Trending 15m."""
    t0 = time.perf_counter()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return RecommendationResponse(
        customer_id=customer_id,
        recent_session_items=[],
        recommendations=[],
        latency_ms=latency_ms,
    )


@app.get("/api/v1/outfit/{article_id}", response_model=list[ScoredProductItem])
def recommend_outfit(article_id: str, top_k: int = 6) -> list[ScoredProductItem]:
    """Complete-the-Look cross-category outfit recommendation (`cooc_outfit` + visual style similarity)."""
    _ = normalize_article_id(article_id)
    return []


@app.post("/api/v1/events")
def record_user_event(event: FashionEvent) -> dict[str, Any]:
    """Validate user interaction event (`view`, `click`, `add_to_cart`, `purchase`) for Redis & Kafka."""
    return {
        "status": "validated_scaffold",
        "persisted": False,
        "event_id": event.event_id,
        "customer_id": event.customer_id,
        "article_id": event.article_id,
        "event_type": event.event_type,
    }
