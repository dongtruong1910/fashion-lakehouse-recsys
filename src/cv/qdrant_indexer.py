"""Stage 3 CV: Qdrant Vector Database Collection Manager & Filtered ANN Search (`hm_products`)."""

from __future__ import annotations

import os
import time
from typing import Any, Sequence

import numpy as np

from src.contracts.schemas import QdrantProductPayload, ScoredProductItem
from src.utils.id_utils import (
    article_id_to_qdrant_point_id,
    qdrant_point_id_to_article_id,
)


def validate_existing_collection_params(
    vectors_cfg: dict[str, Any],
    visual_dim: int = 768,
    two_tower_dim: int = 64,
) -> None:
    """Verify that an existing Qdrant collection's named vectors match expected dimensions and metrics (A16)."""
    if "visual_emb" not in vectors_cfg or "two_tower_emb" not in vectors_cfg:
        raise ValueError(
            f"Existing Qdrant collection is missing required named vectors ('visual_emb', 'two_tower_emb'): "
            f"found {list(vectors_cfg.keys())}."
        )
    vis_param = vectors_cfg["visual_emb"]
    tt_param = vectors_cfg["two_tower_emb"]

    vis_size = int(getattr(vis_param, "size", vis_param.get("size") if isinstance(vis_param, dict) else -1))
    tt_size = int(getattr(tt_param, "size", tt_param.get("size") if isinstance(tt_param, dict) else -1))
    if vis_size != int(visual_dim):
        raise ValueError(
            f"Qdrant collection dimension mismatch (Finding A16): existing visual_emb.size={vis_size} "
            f"!= requested visual_dim={visual_dim}. Recreate or version the collection for the new encoder."
        )
    if tt_size != int(two_tower_dim):
        raise ValueError(
            f"Qdrant collection dimension mismatch (Finding A16): existing two_tower_emb.size={tt_size} "
            f"!= requested two_tower_dim={two_tower_dim}."
        )


def build_payload_filter(
    detector_class: str | None = None,
    colour_group_name: str | None = None,
    product_type_name: str | None = None,
    index_group_name: str | None = None,
    max_price: float | None = None,
) -> Any | None:
    """Build a Qdrant `Filter` from optional catalog attributes and max price."""
    from qdrant_client.http import models as qmodels

    conditions: list[Any] = []
    keyword_filters = (
        ("detector_class", detector_class),
        ("colour_group_name", colour_group_name),
        ("product_type_name", product_type_name),
        ("index_group_name", index_group_name),
    )
    for field_name, raw_val in keyword_filters:
        if raw_val is not None and str(raw_val).strip():
            conditions.append(
                qmodels.FieldCondition(
                    key=field_name,
                    match=qmodels.MatchValue(value=str(raw_val).strip()),
                )
            )

    if max_price is not None:
        conditions.append(
            qmodels.FieldCondition(
                key="price",
                range=qmodels.Range(lte=float(max_price)),
            )
        )

    if not conditions:
        return None
    return qmodels.Filter(must=conditions)


class QdrantCatalogStore:
    """Manages the `hm_products` Qdrant collection with dual named vectors (`visual_emb`, `two_tower_emb`)."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        collection_name: str | None = None,
        grpc_port: int | None = None,
        prefer_grpc: bool = True,
    ) -> None:
        self.host = host or os.getenv("QDRANT_HOST", "localhost")
        self.port = int(port or os.getenv("QDRANT_PORT", "6333"))
        self.grpc_port = int(grpc_port or os.getenv("QDRANT_GRPC_PORT", "6334"))
        self.prefer_grpc = prefer_grpc
        self.collection_name = collection_name or os.getenv("QDRANT_COLLECTION", "hm_products")
        self._client: Any = None

    @property
    def client(self) -> Any:
        if self._client is None:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(
                host=self.host,
                port=self.port,
                grpc_port=self.grpc_port,
                prefer_grpc=self.prefer_grpc,
                timeout=60,
                check_compatibility=False,
            )
        return self._client

    def ensure_collection(
        self,
        visual_dim: int = 768,
        two_tower_dim: int = 64,
        enable_int8_quantization: bool = True,
        recreate: bool = False,
    ) -> None:
        """Create `hm_products` collection with named vectors and payload indexes, or verify existing compatibility."""
        from qdrant_client.http import models as qmodels

        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in existing:
            if recreate:
                self.client.delete_collection(collection_name=self.collection_name)
            else:
                info = self.client.get_collection(self.collection_name)
                vec_cfg = info.config.params.vectors
                if isinstance(vec_cfg, dict):
                    validate_existing_collection_params(
                        vec_cfg, visual_dim=visual_dim, two_tower_dim=two_tower_dim
                    )
                else:
                    raise ValueError(
                        f"Existing Qdrant collection '{self.collection_name}' does not use Named Vectors."
                    )
                return

        quant_cfg = (
            qmodels.ScalarQuantization(
                scalar=qmodels.ScalarQuantizationConfig(
                    type=qmodels.ScalarType.INT8,
                    quantile=0.99,
                    always_ram=True,
                )
            )
            if enable_int8_quantization
            else None
        )

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "visual_emb": qmodels.VectorParams(
                    size=visual_dim, distance=qmodels.Distance.COSINE
                ),
                "two_tower_emb": qmodels.VectorParams(
                    size=two_tower_dim, distance=qmodels.Distance.DOT
                ),
            },
            quantization_config=quant_cfg,
        )

        for field in (
            "detector_class",
            "product_type_name",
            "colour_group_name",
            "index_group_name",
            "encoder_model_id",
        ):
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field,
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )

        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="price",
            field_schema=qmodels.PayloadSchemaType.FLOAT,
        )

    def upsert_batch(
        self,
        points: Sequence[Any],
        wait: bool = False,
        max_retries: int = 3,
    ) -> None:
        """Upsert a batch of PointStructs into Qdrant with light transient retry."""
        if not points:
            return
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=list(points),
                    wait=wait,
                )
                return
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_retries:
                    time.sleep(0.5 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def wait_for_green(self, timeout_sec: float = 180.0, poll_interval_sec: float = 1.0) -> Any:
        """Wait until collection HNSW & INT8 quantization optimizers finish (status == GREEN)."""
        from qdrant_client.http import models as qmodels

        deadline = time.perf_counter() + timeout_sec
        while True:
            info = self.client.get_collection(self.collection_name)
            status = getattr(info, "status", None)
            if status == qmodels.CollectionStatus.GREEN or str(status).lower() == "green":
                return info
            if time.perf_counter() >= deadline:
                raise TimeoutError(
                    f"Qdrant collection '{self.collection_name}' did not reach GREEN within {timeout_sec}s "
                    f"(last status={status!r})."
                )
            time.sleep(poll_interval_sec)

    def _resolve_search_params(
        self,
        search_params: Any | None,
        exact: bool,
        use_quantization: bool,
        rescore: bool,
        oversampling: float,
    ) -> Any:
        from qdrant_client.http import models as qmodels

        if search_params is not None:
            return search_params
        if exact:
            return qmodels.SearchParams(
                exact=True,
                quantization=qmodels.QuantizationSearchParams(ignore=True),
            )
        if use_quantization:
            return qmodels.SearchParams(
                exact=False,
                quantization=qmodels.QuantizationSearchParams(
                    ignore=False,
                    rescore=rescore,
                    oversampling=oversampling,
                ),
            )
        return qmodels.SearchParams(
            exact=False,
            quantization=qmodels.QuantizationSearchParams(ignore=True),
        )

    @staticmethod
    def _to_float_list(vec: Sequence[float] | Any) -> list[float]:
        if hasattr(vec, "tolist"):
            return [float(x) for x in vec.tolist()]
        return [float(x) for x in vec]

    @staticmethod
    def _points_to_scored_items(
        points: Sequence[Any],
        source_tag: str,
        is_visual: bool,
    ) -> list[ScoredProductItem]:
        items: list[ScoredProductItem] = []
        for pt in points:
            payload = pt.payload or {}
            raw_aid = payload.get("article_id")
            article_id = str(raw_aid) if raw_aid else qdrant_point_id_to_article_id(int(pt.id))
            det_cls = str(payload.get("detector_class") or "other")
            score = float(pt.score)
            items.append(
                ScoredProductItem(
                    article_id=article_id,
                    prod_name=str(payload.get("prod_name") or ""),
                    product_type_name=str(payload.get("product_type_name") or ""),
                    colour_group_name=str(payload.get("colour_group_name") or ""),
                    detector_class=det_cls,
                    price=float(payload.get("price") or 0.0),
                    image_rel_path=str(payload.get("image_rel_path") or ""),
                    final_score=score,
                    visual_similarity=score if is_visual else None,
                    personalization_score=None if is_visual else score,
                    candidate_sources=[source_tag],
                    explanation=(
                        f"Visual cosine={score:.4f} ({det_cls})"
                        if is_visual
                        else f"Two-Tower dot={score:.4f} ({det_cls})"
                    ),
                    graphical_appearance_name=str(payload.get("graphical_appearance_name") or ""),
                    index_group_name=str(payload.get("index_group_name") or ""),
                )
            )
        return items

    def update_two_tower_vectors(
        self,
        article_ids: Sequence[str],
        vectors: Sequence[Sequence[float]] | Any,
        batch_size: int = 1000,
        wait: bool = False,
        max_retries: int = 3,
    ) -> int:
        """Non-destructively update `two_tower_emb` named vectors without touching `visual_emb` or payload."""
        from qdrant_client.http import models as qmodels

        n_ids = len(article_ids)
        n_vecs = len(vectors)
        if n_ids != n_vecs:
            raise ValueError(f"Length mismatch: article_ids={n_ids} != vectors={n_vecs}.")
        if n_ids == 0:
            return 0

        updated = 0
        for start in range(0, n_ids, int(batch_size)):
            end = min(start + int(batch_size), n_ids)
            chunk_points = [
                qmodels.PointVectors(
                    id=article_id_to_qdrant_point_id(article_ids[idx]),
                    vector={"two_tower_emb": self._to_float_list(vectors[idx])},
                )
                for idx in range(start, end)
            ]
            last_exc: Exception | None = None
            for attempt in range(max_retries):
                try:
                    self.client.update_vectors(
                        collection_name=self.collection_name,
                        points=chunk_points,
                        wait=wait,
                    )
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt + 1 < max_retries:
                        time.sleep(0.5 * (attempt + 1))
            if last_exc is not None:
                raise last_exc
            updated += len(chunk_points)
        return updated

    def search_visual(
        self,
        query_vector: Sequence[float] | Any,
        top_k: int = 12,
        detector_class: str | None = None,
        colour_group_name: str | None = None,
        product_type_name: str | None = None,
        index_group_name: str | None = None,
        max_price: float | None = None,
        search_params: Any | None = None,
        exact: bool = False,
        use_quantization: bool = True,
        rescore: bool = True,
        oversampling: float = 2.0,
        score_threshold: float | None = None,
    ) -> list[ScoredProductItem]:
        """Search `visual_emb` via `query_points()` with optional metadata filters & INT8 rescoring."""
        vec_list = self._to_float_list(query_vector)
        query_filter = build_payload_filter(
            detector_class=detector_class,
            colour_group_name=colour_group_name,
            product_type_name=product_type_name,
            index_group_name=index_group_name,
            max_price=max_price,
        )
        resolved_params = self._resolve_search_params(
            search_params=search_params,
            exact=exact,
            use_quantization=use_quantization,
            rescore=rescore,
            oversampling=oversampling,
        )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vec_list,
            using="visual_emb",
            query_filter=query_filter,
            search_params=resolved_params,
            limit=int(top_k),
            with_payload=True,
            score_threshold=score_threshold,
        )
        return self._points_to_scored_items(
            response.points, source_tag="qdrant_visual_search", is_visual=True
        )

    def search_visual_with_vectors(
        self,
        query_vector: Sequence[float] | Any,
        top_k: int = 50,
        detector_class: str | None = None,
        colour_group_name: str | None = None,
        product_type_name: str | None = None,
        index_group_name: str | None = None,
        max_price: float | None = None,
        search_params: Any | None = None,
        exact: bool = False,
        use_quantization: bool = True,
        rescore: bool = True,
        oversampling: float = 2.0,
        score_threshold: float | None = None,
    ) -> tuple[list[ScoredProductItem], np.ndarray]:
        """Search `visual_emb` returning both ScoredProductItems (with 4 attributes) and `(N, D)` float32 vectors."""
        vec_list = self._to_float_list(query_vector)
        query_filter = build_payload_filter(
            detector_class=detector_class,
            colour_group_name=colour_group_name,
            product_type_name=product_type_name,
            index_group_name=index_group_name,
            max_price=max_price,
        )
        resolved_params = self._resolve_search_params(
            search_params=search_params,
            exact=exact,
            use_quantization=use_quantization,
            rescore=rescore,
            oversampling=oversampling,
        )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vec_list,
            using="visual_emb",
            query_filter=query_filter,
            search_params=resolved_params,
            limit=int(top_k),
            with_payload=True,
            with_vectors=["visual_emb"],
            score_threshold=score_threshold,
        )
        items = self._points_to_scored_items(
            response.points, source_tag="qdrant_visual_search", is_visual=True
        )
        if not response.points:
            return items, np.empty((0, 0), dtype=np.float32)

        vec_rows: list[np.ndarray] = []
        for pt in response.points:
            raw_vec = getattr(pt, "vector", None)
            if isinstance(raw_vec, dict):
                raw_vec = raw_vec.get("visual_emb")
            if raw_vec is None:
                raise ValueError(f"Qdrant point {pt.id} missing 'visual_emb' vector in response.")
            vec_rows.append(np.asarray(raw_vec, dtype=np.float32))
        return items, np.stack(vec_rows, axis=0).astype(np.float32)

    def search_two_tower(
        self,
        user_vector: Sequence[float] | Any,
        top_k: int = 50,
        detector_class: str | None = None,
        colour_group_name: str | None = None,
        product_type_name: str | None = None,
        index_group_name: str | None = None,
        max_price: float | None = None,
        search_params: Any | None = None,
        exact: bool = False,
        use_quantization: bool = True,
        rescore: bool = True,
        oversampling: float = 2.0,
        score_threshold: float | None = None,
    ) -> list[ScoredProductItem]:
        """Search `two_tower_emb` via `query_points()` using Dot product retrieval."""
        vec_list = self._to_float_list(user_vector)
        query_filter = build_payload_filter(
            detector_class=detector_class,
            colour_group_name=colour_group_name,
            product_type_name=product_type_name,
            index_group_name=index_group_name,
            max_price=max_price,
        )
        resolved_params = self._resolve_search_params(
            search_params=search_params,
            exact=exact,
            use_quantization=use_quantization,
            rescore=rescore,
            oversampling=oversampling,
        )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=vec_list,
            using="two_tower_emb",
            query_filter=query_filter,
            search_params=resolved_params,
            limit=int(top_k),
            with_payload=True,
            score_threshold=score_threshold,
        )
        return self._points_to_scored_items(
            response.points, source_tag="qdrant_two_tower", is_visual=False
        )

    @staticmethod
    def build_point_struct(
        payload: QdrantProductPayload,
        visual_vec: list[float],
        two_tower_vec: list[float] | None = None,
    ) -> Any:
        """Build a Qdrant PointStruct enforcing the integer point ID and schema contract."""
        from qdrant_client.http import models as qmodels

        vectors: dict[str, list[float]] = {"visual_emb": visual_vec}
        if two_tower_vec is not None:
            vectors["two_tower_emb"] = two_tower_vec

        return qmodels.PointStruct(
            id=article_id_to_qdrant_point_id(payload.article_id),
            vector=vectors,
            payload=payload.model_dump(),
        )
