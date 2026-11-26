"""Visual Search runtime container for FastAPI Serving (`WP-1` Vertical Slice)."""

from __future__ import annotations

import io
import os
import time
from typing import Any

import numpy as np
from PIL import Image

from src.contracts.schemas import VisualSearchResponse
from src.cv.embedder import MultimodalEmbedder, compose_image_text_vector
from src.cv.qdrant_indexer import QdrantCatalogStore
from src.utils.config import get_model_config


def _default_embedder_device() -> str:
    env_dev = os.getenv("EMBEDDER_DEVICE")
    if env_dev:
        return env_dev.strip()
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class VisualSearchRuntime:
    """Manages Qdrant catalog store and lazy-loaded multimodal encoder for `/api/v1/visual-search`."""

    def __init__(
        self,
        store: QdrantCatalogStore | None = None,
        embedder: Any | None = None,
        candidate_key: str | None = None,
        device: str | None = None,
    ) -> None:
        cv_cfg = get_model_config()["cv"]
        self.candidate_key = candidate_key or str(cv_cfg["active_encoder"])
        spec = cv_cfg["zeroshot_candidates"][self.candidate_key]
        self.expected_model_id = str(spec["model_id"])
        self.device = device or _default_embedder_device()
        self.store = store or QdrantCatalogStore()
        self._embedder = embedder

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = MultimodalEmbedder(
                candidate_key=self.candidate_key,
                device=self.device,
            )
        return self._embedder

    def is_embedder_loaded(self) -> bool:
        if self._embedder is None:
            return False
        if hasattr(self._embedder, "_model"):
            return getattr(self._embedder, "_model") is not None
        return True

    def get_encoder_status(self) -> dict[str, Any]:
        model_id = getattr(self._embedder, "model_id", self.expected_model_id)
        device = getattr(self._embedder, "device", self.device)
        return {
            "model_id": str(model_id),
            "loaded": self.is_embedder_loaded(),
            "device": str(device),
        }

    def check_qdrant_ready(self) -> dict[str, Any]:
        """Ping Qdrant and report collection readiness without raising unhandled exceptions."""
        try:
            info = self.store.client.get_collection(self.store.collection_name)
            points_count = int(getattr(info, "points_count", 0) or 0)
            status = str(getattr(info, "status", "unknown")).lower()
            return {
                "status": "ok" if points_count > 0 else "empty",
                "collection": self.store.collection_name,
                "points_count": points_count,
                "collection_status": status,
            }
        except Exception as exc:
            return {
                "status": "error",
                "collection": self.store.collection_name,
                "error": str(exc),
            }

    def encode_image_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Decode uploaded image bytes and extract an L2-normalized embedding."""
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
            vecs = self.embedder.encode_images([rgb_img])
        return np.asarray(vecs[0], dtype=np.float32)

    def encode_text(self, text_query: str) -> np.ndarray:
        """Extract an L2-normalized text embedding."""
        vecs = self.embedder.encode_texts([text_query])
        return np.asarray(vecs[0], dtype=np.float32)

    def search(
        self,
        image_bytes: bytes | None = None,
        text_query: str | None = None,
        alpha: float = 0.75,
        detector_class: str | None = None,
        colour_group_name: str | None = None,
        customer_id: str | None = None,
        top_k: int = 12,
    ) -> VisualSearchResponse:
        """Execute Image-only, Text-only, or Composed Image+Text search against Qdrant."""
        clean_text = text_query.strip() if text_query and text_query.strip() else None
        if image_bytes is None and clean_text is None:
            raise ValueError("Provide at least one of 'image' or non-empty 'text_query'.")

        t0 = time.perf_counter()
        if image_bytes is not None and clean_text is not None:
            img_vec = self.encode_image_bytes(image_bytes)
            txt_vec = self.encode_text(clean_text)
            query_vec = compose_image_text_vector(img_vec, txt_vec, alpha=alpha)
        elif image_bytes is not None:
            query_vec = self.encode_image_bytes(image_bytes)
        else:
            assert clean_text is not None
            query_vec = self.encode_text(clean_text)

        results = self.store.search_visual(
            query_vector=query_vec,
            top_k=top_k,
            detector_class=detector_class,
            colour_group_name=colour_group_name,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return VisualSearchResponse(
            customer_id=customer_id,
            selected_box_id=0 if image_bytes is not None else None,
            detections=[],
            results=results,
            latency_ms=latency_ms,
        )

    def unload(self) -> None:
        if self._embedder is not None and hasattr(self._embedder, "unload"):
            self._embedder.unload()
