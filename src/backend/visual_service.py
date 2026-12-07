"""Full 3-Stage Multimodal Visual Search Runtime for FastAPI Serving (`WP-6` Batch 6A).

Supports:
- Stage 1: Garment Detection (`YOLO11m ONNX FP16` on CUDA, auto-fallback to `yolo11m_fashion_best.pt` on CPU)
- Stage 2: Multimodal Image/Text Encoding (`Marqo/marqo-fashionSigLIP`, 768d)
- Stage 2.5: Multi-Task Attribute & Metric Head (`AttrMetricHeadONNXRunner`, CPU 0 MB VRAM)
- Stage 3: Qdrant Filtered ANN (`search_visual_with_vectors`, fallback if filter returns 0 hits)
- Stage 3.5: Hierarchical Visual Re-ranker (`rerank_visual_candidates`, < 1 ms CPU)
- Personalization: Two-Tower z-score re-ranking with `beta = 0.01`
- Full backward compatibility with `WP-1` vertical-slice tests (`tests/test_wp1_batch1c.py`).
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image

from src.contracts.schemas import (
    BoundingBoxDetection,
    PredictedAttributes,
    ScoredProductItem,
    VisualSearchResponse,
)
from src.cv.attribute_metric_head import AttrMetricHeadONNXRunner, rerank_visual_candidates
from src.cv.detector import GarmentDetector
from src.cv.embedder import MultimodalEmbedder, compose_image_text_vector
from src.cv.qdrant_indexer import QdrantCatalogStore
from src.utils.config import PROJECT_ROOT, get_model_config, get_paths_config


def _resolve_repo_path(path_value: str | Path) -> Path:
    p = Path(path_value)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _has_cuda_enabled(device_override: str | None = None) -> bool:
    """Check whether CUDA is available and not disabled via `VISION_DEVICE=cpu` or `device_override`."""
    if device_override is not None and str(device_override).strip().lower() == "cpu":
        return False
    env_vision = os.getenv("VISION_DEVICE", "cuda").strip().lower()
    if env_vision == "cpu":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_detector_weights_and_device(
    device_override: str | None = None,
    onnx_weights_path: str | Path | None = None,
    pt_weights_path: str | Path | None = None,
) -> tuple[Path, str, bool]:
    """Select YOLO11m weights based on CUDA availability (Hardware Fallback Playbook Section 2.2).

    - When CUDA is available and `VISION_DEVICE != 'cpu'`: uses `models/yolo11m_fashion_fp16.onnx` (`cuda`).
    - When CPU-only: strictly falls back to `models/yolo11m_fashion_best.pt` (`cpu`) to avoid FP16 ONNX CPU errors.
    """
    model_paths = get_paths_config()["models"]
    onnx_p = _resolve_repo_path(onnx_weights_path or model_paths["yolo_onnx"])
    pt_p = _resolve_repo_path(pt_weights_path or "models/yolo11m_fashion_best.pt")

    use_cuda = _has_cuda_enabled(device_override=device_override)
    if not use_cuda:
        # Never fall back to FP16 ONNX on CPU even when .pt weights are absent on disk
        return pt_p, "cpu", False
    if onnx_p.exists():
        return onnx_p, "cuda", True
    if pt_p.exists():
        return pt_p, "cuda", False
    return onnx_p, "cuda", True


def _default_embedder_device() -> str:
    env_dev = os.getenv("EMBEDDER_DEVICE") or os.getenv("VISION_DEVICE")
    if env_dev and env_dev.strip().lower() == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return env_dev.strip() if env_dev else "cuda"
        return "cpu"
    except Exception:
        return "cpu"


def _select_detection_box(
    detections: list[BoundingBoxDetection],
    box_id: int | None = None,
) -> BoundingBoxDetection | None:
    if not detections:
        return None
    if box_id is not None:
        for det in detections:
            if int(det.box_id) == int(box_id):
                return det
    # Pick highest confidence * area box
    def _score_box(det: BoundingBoxDetection) -> float:
        x1, y1, x2, y2 = det.bbox_xyxy
        area = max(1.0, (x2 - x1) * (y2 - y1))
        return float(det.confidence) * area

    return max(detections, key=_score_box)


class VisualSearchRuntime:
    """Manages YOLO11m detector, FashionSigLIP embedder, Stage 2.5/3.5 AttrMetricHead, and Qdrant."""

    def __init__(
        self,
        store: QdrantCatalogStore | None = None,
        embedder: Any | None = None,
        candidate_key: str | None = None,
        device: str | None = None,
        detector: Any | None = None,
        attr_runner: Any | None = None,
        recsys_service: Any | None = None,
        catalog_store: Any | None = None,
        full_mode: bool | None = None,
        default_beta: float | None = None,
    ) -> None:
        model_cfg = get_model_config()
        cv_cfg = model_cfg["cv"]
        rec_cfg = model_cfg["recsys"]

        self.candidate_key = candidate_key or str(cv_cfg["active_encoder"])
        spec = cv_cfg["zeroshot_candidates"][self.candidate_key]
        self.expected_model_id = str(spec["model_id"])
        self.device = device or _default_embedder_device()
        self.default_beta = float(
            default_beta
            if default_beta is not None
            else rec_cfg.get("visual_search_personalization_beta", 0.01)
        )

        self.store = store or QdrantCatalogStore()
        self._embedder = embedder
        self._detector = detector
        self._attr_runner = attr_runner
        self.recsys_service = recsys_service
        self.catalog_store = catalog_store

        # Preserve 100% compatibility with legacy WP-1 tests (`tests/test_wp1_batch1c.py`)
        # which construct `VisualSearchRuntime(store=..., embedder=fake, device="cpu")` without full pipeline args.
        if full_mode is None:
            self.vertical_slice_compat: bool = (
                embedder is not None
                and detector is None
                and attr_runner is None
                and recsys_service is None
                and catalog_store is None
            )
        else:
            self.vertical_slice_compat = not bool(full_mode)

        det_weights, det_dev, _ = resolve_detector_weights_and_device(device_override=self.device)
        self.detector_weights_path: Path = det_weights
        self.detector_device: str = det_dev

    def load(self) -> None:
        """Eagerly load Vision models with Windows CUDA DLL hygiene (`import torch` before ONNX)."""
        try:
            import torch as _torch  # noqa: F401  # Windows CUDA/cuDNN DLL guard before ONNX
        except Exception:
            pass
        if not self.vertical_slice_compat:
            _ = self.detector
            if self._detector is not None and hasattr(self._detector, "load"):
                self._detector.load()
            _ = self.attr_runner
            if self._attr_runner is not None and hasattr(self._attr_runner, "load"):
                self._attr_runner.load()
        if hasattr(self.embedder, "load"):
            self.embedder.load()

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            self._embedder = MultimodalEmbedder(
                candidate_key=self.candidate_key,
                device=self.device,
            )
        return self._embedder

    @property
    def detector(self) -> Any | None:
        if self._detector is None and not self.vertical_slice_compat:
            det_weights, det_dev, _ = resolve_detector_weights_and_device(device_override=self.device)
            self.detector_weights_path = det_weights
            self.detector_device = det_dev
            if det_weights.exists():
                self._detector = GarmentDetector(weights_path=det_weights, device=det_dev)
        return self._detector

    @property
    def attr_runner(self) -> Any | None:
        if self._attr_runner is None and not self.vertical_slice_compat:
            model_paths = get_paths_config()["models"]
            onnx_p = _resolve_repo_path(model_paths["attr_metric_head_onnx"])
            meta_p = _resolve_repo_path(model_paths["attr_metric_head_meta"])
            if onnx_p.exists() and meta_p.exists():
                self._attr_runner = AttrMetricHeadONNXRunner(onnx_path=onnx_p, meta_path=meta_p)
        return self._attr_runner

    def is_embedder_loaded(self) -> bool:
        if self._embedder is None:
            return False
        if hasattr(self._embedder, "_model"):
            return getattr(self._embedder, "_model") is not None
        return True

    def is_detector_loaded(self) -> bool:
        if self._detector is None:
            return False
        if hasattr(self._detector, "_model"):
            return getattr(self._detector, "_model") is not None
        return True

    def is_attr_head_loaded(self) -> bool:
        if self._attr_runner is None:
            return False
        if hasattr(self._attr_runner, "_session"):
            return getattr(self._attr_runner, "_session") is not None
        return True

    def get_encoder_status(self) -> dict[str, Any]:
        model_id = getattr(self._embedder, "model_id", self.expected_model_id)
        device = getattr(self._embedder, "device", self.device)
        return {
            "model_id": str(model_id),
            "loaded": self.is_embedder_loaded(),
            "device": str(device),
        }

    def get_models_status(self) -> dict[str, Any]:
        det_weights = Path(getattr(self._detector, "weights_path", str(self.detector_weights_path)))
        try:
            weights_display = det_weights.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            weights_display = str(det_weights).replace("\\", "/")
        det_device = getattr(self._detector, "device", self.detector_device)
        return {
            "yolo": {
                "loaded": self.is_detector_loaded(),
                "weights": weights_display,
                "device": str(det_device),
            },
            "visual_encoder": self.get_encoder_status(),
            "attr_metric_head": {
                "loaded": self.is_attr_head_loaded(),
                "device": "cpu",
            },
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

    def encode_image_pil(self, rgb_img: Image.Image) -> np.ndarray:
        vecs = self.embedder.encode_images([rgb_img])
        return np.asarray(vecs[0], dtype=np.float32)

    def encode_image_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Decode uploaded image bytes and extract an L2-normalized embedding."""
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
            return self.encode_image_pil(rgb_img)

    def encode_text(self, text_query: str) -> np.ndarray:
        """Extract an L2-normalized text embedding."""
        vecs = self.embedder.encode_texts([text_query])
        return np.asarray(vecs[0], dtype=np.float32)

    def _query_qdrant_candidates(
        self,
        query_vec: np.ndarray,
        fetch_k: int,
        detector_class: str | None,
        colour_group_name: str | None,
        need_vectors: bool,
    ) -> tuple[list[ScoredProductItem], np.ndarray | None, bool]:
        """Query Qdrant with optional vector retrieval and 1-time fallback dropping `detector_class`."""
        used_fallback = False

        def _run_once(det_cls: str | None) -> tuple[list[ScoredProductItem], np.ndarray | None]:
            if need_vectors and hasattr(self.store, "search_visual_with_vectors"):
                try:
                    items, vecs = self.store.search_visual_with_vectors(
                        query_vector=query_vec,
                        top_k=fetch_k,
                        detector_class=det_cls,
                        colour_group_name=colour_group_name,
                    )
                    return items, vecs
                except (ValueError, AttributeError):
                    pass
            items = self.store.search_visual(
                query_vector=query_vec,
                top_k=fetch_k,
                detector_class=det_cls,
                colour_group_name=colour_group_name,
            )
            return items, None

        items, vecs = _run_once(detector_class)
        if not items and detector_class is not None:
            items, vecs = _run_once(None)
            used_fallback = True
        return items, vecs, used_fallback

    def search(
        self,
        image_bytes: bytes | None = None,
        text_query: str | None = None,
        alpha: float = 0.75,
        detector_class: str | None = None,
        colour_group_name: str | None = None,
        customer_id: str | None = None,
        top_k: int = 12,
        box_id: int | None = None,
        enable_detection: bool = True,
        enable_stage35: bool = True,
        enable_personalization: bool = True,
        beta: float | None = None,
    ) -> VisualSearchResponse:
        """Execute Image-only, Text-only, or Composed Image+Text search with Full 3-Stage pipeline."""
        clean_text = text_query.strip() if text_query and text_query.strip() else None
        if image_bytes is None and clean_text is None:
            raise ValueError("Provide at least one of 'image' or non-empty 'text_query'.")

        t0 = time.perf_counter()

        # Legacy WP-1 vertical-slice fast path for exact backward compatibility
        if self.vertical_slice_compat:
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
                predicted_attributes=None,
            )

        # --- Full 3-Stage Production Pipeline ---
        detections: list[BoundingBoxDetection] = []
        selected_box: BoundingBoxDetection | None = None
        selected_box_id: int | None = None
        img_vec: np.ndarray | None = None
        predicted_attributes: PredictedAttributes | None = None
        q_attr_out: dict[str, np.ndarray] | None = None
        q_refined_emb: np.ndarray | None = None

        # Stage 1: Garment Detection & Crop
        if image_bytes is not None:
            with Image.open(io.BytesIO(image_bytes)) as raw_img:
                rgb_img = raw_img.convert("RGB")
                crop_img = rgb_img
                if enable_detection and self.detector is not None:
                    try:
                        detections = list(self.detector.detect(rgb_img))
                    except Exception:
                        detections = []

                selected_box = _select_detection_box(detections, box_id=box_id)
                if selected_box is not None:
                    selected_box_id = int(selected_box.box_id)
                    candidate_crop = GarmentDetector.crop_box(rgb_img, selected_box.bbox_xyxy)
                    if candidate_crop.size[0] >= 16 and candidate_crop.size[1] >= 16:
                        crop_img = candidate_crop
                else:
                    selected_box_id = 0

                # Stage 2: Image Embedding
                img_vec = self.encode_image_pil(crop_img)

        # Stage 2: Text & Composed Embedding
        if img_vec is not None and clean_text is not None:
            txt_vec = self.encode_text(clean_text)
            query_vec = compose_image_text_vector(img_vec, txt_vec, alpha=alpha)
        elif img_vec is not None:
            query_vec = img_vec
        else:
            assert clean_text is not None
            query_vec = self.encode_text(clean_text)

        # Stage 2.5: Multi-Task Attribute & Metric Head (CPU, 0 MB VRAM)
        runner = self.attr_runner
        if img_vec is not None and runner is not None:
            try:
                q_attr_out = runner.predict_batch(img_vec.reshape(1, -1))
                single_probs = {
                    k: v[0] for k, v in q_attr_out.items() if k.startswith("probs_")
                }
                predicted_attributes = runner.predict_top1_attributes(single_probs)
                q_refined_emb = np.asarray(q_attr_out["refined_emb"][0], dtype=np.float32)
            except Exception:
                q_attr_out = None
                predicted_attributes = None
                q_refined_emb = None

        # Stage 3: Qdrant Filtered ANN (Top-50 for Stage 3.5 re-ranking)
        effective_detector_class = detector_class or (
            selected_box.detector_class if selected_box is not None else None
        )
        need_stage35 = bool(enable_stage35 and img_vec is not None and runner is not None and q_refined_emb is not None)
        fetch_k = max(50, int(top_k)) if (need_stage35 or enable_personalization) else int(top_k)

        items, cand_embs, filter_fallback = self._query_qdrant_candidates(
            query_vec=query_vec,
            fetch_k=fetch_k,
            detector_class=effective_detector_class,
            colour_group_name=colour_group_name,
            need_vectors=need_stage35,
        )

        stage35_applied = False
        # Stage 3.5: Hierarchical Visual Re-ranker (< 1 ms CPU)
        if (
            need_stage35
            and items
            and cand_embs is not None
            and cand_embs.ndim == 2
            and cand_embs.shape[0] == len(items)
            and q_attr_out is not None
            and q_refined_emb is not None
            and runner is not None
        ):
            try:
                cand_out = runner.predict_batch(cand_embs)
                cand_refined = np.asarray(cand_out["refined_emb"], dtype=np.float32)
                label_to_idx = getattr(runner, "label_to_idx", {})

                cand_attr_indices = {
                    "product_type": np.asarray(
                        [label_to_idx.get("product_type", {}).get(it.product_type_name, -1) for it in items],
                        dtype=np.int64,
                    ),
                    "colour": np.asarray(
                        [label_to_idx.get("colour", {}).get(it.colour_group_name, -1) for it in items],
                        dtype=np.int64,
                    ),
                    "pattern": np.asarray(
                        [label_to_idx.get("pattern", {}).get(it.graphical_appearance_name, -1) for it in items],
                        dtype=np.int64,
                    ),
                    "index_group": np.asarray(
                        [label_to_idx.get("index_group", {}).get(it.index_group_name, -1) for it in items],
                        dtype=np.int64,
                    ),
                }
                query_attr_probs = {
                    "product_type": q_attr_out["probs_product_type"][0],
                    "colour": q_attr_out["probs_colour"][0],
                    "pattern": q_attr_out["probs_pattern"][0],
                    "index_group": q_attr_out["probs_index_group"][0],
                }
                rerank_res = rerank_visual_candidates(
                    query_orig_vec=query_vec,
                    query_refined_vec=q_refined_emb,
                    query_attr_probs=query_attr_probs,
                    cand_orig_vecs=cand_embs,
                    cand_refined_vecs=cand_refined,
                    cand_attr_indices=cand_attr_indices,
                    weights=getattr(runner, "selected_rerank_weights", {"vis": 0.3, "metric": 0.7}),
                )
                order = rerank_res["order"].tolist()
                reordered: list[ScoredProductItem] = []
                for idx in order:
                    it = items[idx]
                    it.visual_similarity = round(float(rerank_res["visual_scores"][idx]), 6)
                    it.metric_similarity = round(float(rerank_res["metric_scores"][idx]), 6)
                    it.final_score = round(float(rerank_res["final_scores"][idx]), 6)
                    if "stage35_reranker" not in it.candidate_sources:
                        it.candidate_sources.append("stage35_reranker")
                    reordered.append(it)
                items = reordered
                stage35_applied = True
            except Exception:
                stage35_applied = False

        # Personalization via Two-Tower z-score (beta = 0.01)
        effective_beta = float(self.default_beta if beta is None else beta)
        personalization_applied = False
        if (
            enable_personalization
            and customer_id
            and items
            and effective_beta != 0.0
            and self.recsys_service is not None
            and self.catalog_store is not None
            and getattr(self.catalog_store, "has_tt_embeddings", False)
        ):
            try:
                user_emb, _, _ = self.recsys_service.get_user_embedding(customer_id)
                if user_emb is not None:
                    cand_tt_vecs = self.catalog_store.get_tt_vectors_batch(
                        [it.article_id for it in items]
                    )
                    tt_scores = (cand_tt_vecs @ np.asarray(user_emb, dtype=np.float32)).astype(np.float32)
                    tt_mean = float(np.mean(tt_scores))
                    tt_std = float(np.std(tt_scores))
                    z_tt = (tt_scores - tt_mean) / (tt_std + 1e-6)
                    for i, it in enumerate(items):
                        it.personalization_score = round(float(tt_scores[i]), 6)
                        it.final_score = round(float(it.final_score) + effective_beta * float(z_tt[i]), 6)
                        if "two_tower_personalization" not in it.candidate_sources:
                            it.candidate_sources.append("two_tower_personalization")
                    items.sort(key=lambda x: x.final_score, reverse=True)
                    personalization_applied = True
            except Exception:
                personalization_applied = False

        # Slice Top-K and craft rich human-readable explanation
        final_items = items[: int(top_k)]
        expl_parts: list[str] = []
        if selected_box is not None:
            expl_parts.append(f"YOLO11m[{selected_box.detector_class}]")
        elif effective_detector_class:
            expl_parts.append(f"Filter[{effective_detector_class}]")
        if filter_fallback:
            expl_parts.append("FilterFallback")
        if clean_text is not None:
            expl_parts.append(f"Composed(α={alpha:.2f})" if img_vec is not None else "TextSearch")
        if stage35_applied and predicted_attributes is not None:
            expl_parts.append(
                f"Stage 3.5 ({predicted_attributes.product_type.label}, {predicted_attributes.colour.label})"
            )
        if personalization_applied:
            expl_parts.append(f"Personalization β={effective_beta:g}")

        if expl_parts:
            prefix = " + ".join(expl_parts)
            for it in final_items:
                it.explanation = prefix

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return VisualSearchResponse(
            customer_id=customer_id,
            selected_box_id=selected_box_id,
            detections=detections,
            results=final_items,
            latency_ms=latency_ms,
            predicted_attributes=predicted_attributes,
        )

    def unload(self) -> None:
        if self._detector is not None and hasattr(self._detector, "unload"):
            self._detector.unload()
        if self._embedder is not None and hasattr(self._embedder, "unload"):
            self._embedder.unload()
        if self._attr_runner is not None and hasattr(self._attr_runner, "unload"):
            self._attr_runner.unload()
