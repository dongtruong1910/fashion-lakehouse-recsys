"""Unit tests for WP-1 Batch 1C (TASK-CV-03 Qdrant Indexing, INT8 Benchmark & FastAPI Visual Search)."""

from __future__ import annotations

import io
import unittest

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow as pa

from scripts.index_qdrant_catalog import (
    compute_latency_percentiles,
    compute_recall_at_k,
    resolve_qdrant_targets,
    validate_visual_embeddings_table,
)
from src.backend.main import app
from src.backend.visual_service import VisualSearchRuntime
from src.contracts.schemas import ScoredProductItem
from src.cv.qdrant_indexer import QdrantCatalogStore, build_payload_filter
from src.utils.config import get_paths_config


class _FakeQueryPoint:
    def __init__(self, pid: int, score: float, payload: dict) -> None:
        self.id = pid
        self.score = score
        self.payload = payload


class _FakeQueryResponse:
    def __init__(self, points: list[_FakeQueryPoint]) -> None:
        self.points = points


class _FakeQdrantClient:
    """Strict mock that implements `query_points()` and intentionally omits deprecated `search()`."""

    def __init__(self, points_count: int = 105099) -> None:
        self.points_count = points_count
        self.calls: list[dict] = []

    def get_collection(self, collection_name: str) -> object:
        class _Info:
            def __init__(self, count: int) -> None:
                self.points_count = count
                self.status = "green"

        return _Info(self.points_count)

    def query_points(self, **kwargs) -> _FakeQueryResponse:
        self.calls.append(kwargs)
        return _FakeQueryResponse(
            [
                _FakeQueryPoint(
                    pid=108775015,
                    score=0.985,
                    payload={
                        "article_id": "0108775015",
                        "prod_name": "Strap top",
                        "product_type_name": "Vest top",
                        "colour_group_name": "Black",
                        "detector_class": "top",
                        "price": 0.0169,
                        "image_rel_path": "010/0108775015.jpg",
                    },
                )
            ]
        )


class _FakeEmbedder:
    model_id = "Marqo/marqo-fashionSigLIP"
    device = "cpu"
    _model = object()

    def __init__(self) -> None:
        self.img_calls = 0
        self.txt_calls = 0

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        self.img_calls += 1
        vec = np.zeros((len(images), 768), dtype=np.float32)
        vec[:, 0] = 1.0
        return vec

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        self.txt_calls += 1
        vec = np.zeros((len(texts), 768), dtype=np.float32)
        vec[:, 1] = 1.0
        return vec


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


class TestBatch1CQdrantAndFastAPI(unittest.TestCase):
    def test_qdrant_filter_builder_and_query_points_wrapper(self) -> None:
        self.assertIsNone(build_payload_filter())

        flt = build_payload_filter(
            detector_class="top",
            colour_group_name="Black",
            max_price=0.05,
        )
        self.assertIsNotNone(flt)
        assert flt is not None
        self.assertEqual(len(flt.must), 3)
        keys = [cond.key for cond in flt.must]
        self.assertEqual(keys, ["detector_class", "colour_group_name", "price"])

        fake_client = _FakeQdrantClient()
        self.assertFalse(hasattr(fake_client, "search"))
        store = QdrantCatalogStore(collection_name="hm_products")
        store._client = fake_client

        q_vec = np.zeros(768, dtype=np.float32)
        q_vec[0] = 1.0
        results = store.search_visual(
            query_vector=q_vec,
            top_k=5,
            detector_class="top",
            colour_group_name="Black",
            max_price=0.05,
        )
        self.assertEqual(len(results), 1)
        self.assertIsInstance(results[0], ScoredProductItem)
        self.assertEqual(results[0].article_id, "0108775015")
        self.assertAlmostEqual(results[0].visual_similarity or 0.0, 0.985, places=4)

        self.assertEqual(len(fake_client.calls), 1)
        call_kw = fake_client.calls[0]
        self.assertEqual(call_kw["using"], "visual_emb")
        self.assertEqual(call_kw["collection_name"], "hm_products")
        self.assertEqual(call_kw["limit"], 5)
        self.assertTrue(call_kw["search_params"].quantization.rescore)
        self.assertEqual(call_kw["search_params"].quantization.oversampling, 2.0)

    def test_qdrant_recall_and_latency_metrics(self) -> None:
        exact = [[1, 2, 3, 4], [10, 20, 30, 40]]
        approx = [[1, 2, 9, 4], [10, 99, 88, 77]]
        # Query 0: 3/4 = 0.75; Query 1: 1/4 = 0.25 -> mean = 0.5
        self.assertAlmostEqual(compute_recall_at_k(exact, approx, k=4), 0.5, places=6)

        lat = compute_latency_percentiles([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(lat["p50_ms"], 3.0)
        self.assertEqual(lat["min_ms"], 1.0)
        self.assertEqual(lat["max_ms"], 5.0)
        self.assertGreaterEqual(lat["p95_ms"], lat["p50_ms"])

    def test_smoke_output_isolation_qdrant(self) -> None:
        paths = get_paths_config()
        prod_col, prod_out = resolve_qdrant_targets(paths, smoke_test=False)
        smoke_col, smoke_out = resolve_qdrant_targets(paths, smoke_test=True)

        self.assertEqual(prod_col, "hm_products")
        self.assertEqual(smoke_col, "hm_products_smoke")
        self.assertIn("lakehouse_smoke", str(smoke_out))
        self.assertNotEqual(smoke_out.resolve(), prod_out.resolve())

        with self.assertRaises(ValueError):
            resolve_qdrant_targets(paths, smoke_test=True, collection_override="hm_products")
        with self.assertRaises(ValueError):
            resolve_qdrant_targets(paths, smoke_test=True, output_override=str(prod_out))

    def test_fastapi_visual_search_all_3_modes(self) -> None:
        fake_client = _FakeQdrantClient(points_count=105099)
        store = QdrantCatalogStore(collection_name="hm_products")
        store._client = fake_client
        fake_embedder = _FakeEmbedder()
        runtime = VisualSearchRuntime(store=store, embedder=fake_embedder, device="cpu")
        app.state.visual_service = runtime

        with TestClient(app) as client:
            r_health = client.get("/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["status"], "alive")
            self.assertEqual(r_health.json()["mode"], "vertical_slice_cv")

            r_ready = client.get("/ready")
            self.assertEqual(r_ready.status_code, 200)
            ready_json = r_ready.json()
            self.assertTrue(ready_json["ready"])
            self.assertEqual(ready_json["dependencies"]["qdrant"]["points_count"], 105099)

            png_bytes = _make_png_bytes()

            # (a) Image-only
            r_img = client.post(
                "/api/v1/visual-search",
                data={"top_k": "4"},
                files={"image": ("sample.png", png_bytes, "image/png")},
            )
            self.assertEqual(r_img.status_code, 200)
            self.assertEqual(r_img.json()["selected_box_id"], 0)
            self.assertEqual(r_img.json()["results"][0]["article_id"], "0108775015")

            # (b) Text-only
            r_txt = client.post(
                "/api/v1/visual-search",
                data={"text_query": "black strap top", "top_k": "3"},
            )
            self.assertEqual(r_txt.status_code, 200)
            self.assertIsNone(r_txt.json()["selected_box_id"])

            # (c) Composed Image + Text (alpha=0.7)
            r_comp = client.post(
                "/api/v1/visual-search",
                data={"text_query": "red", "alpha": "0.7", "detector_class": "top", "top_k": "5"},
                files={"image": ("sample.png", png_bytes, "image/png")},
            )
            self.assertEqual(r_comp.status_code, 200)
            last_query_vec = np.asarray(fake_client.calls[-1]["query"], dtype=np.float32)
            self.assertAlmostEqual(float(np.linalg.norm(last_query_vec)), 1.0, places=5)
            self.assertGreater(float(last_query_vec[0]), float(last_query_vec[1]))
            self.assertGreater(float(last_query_vec[1]), 0.0)

            # (d) Validation errors
            r_empty = client.post("/api/v1/visual-search", data={"text_query": "   "})
            self.assertEqual(r_empty.status_code, 400)

            r_bad_det = client.post(
                "/api/v1/visual-search",
                data={"text_query": "dress", "detector_class": "not_a_valid_class"},
            )
            self.assertEqual(r_bad_det.status_code, 422)

            r_bad_alpha = client.post(
                "/api/v1/visual-search",
                data={"text_query": "dress", "alpha": "1.5"},
            )
            self.assertEqual(r_bad_alpha.status_code, 422)

            # (e) /ready returns ready=False cleanly when Qdrant is unreachable
            class _DownQdrantClient:
                def get_collection(self, collection_name: str) -> object:
                    raise ConnectionError("Qdrant offline")

            down_store = QdrantCatalogStore(collection_name="hm_products")
            down_store._client = _DownQdrantClient()
            app.state.visual_service = VisualSearchRuntime(
                store=down_store, embedder=fake_embedder, device="cpu"
            )
            r_not_ready = client.get("/ready")
            self.assertEqual(r_not_ready.status_code, 200)
            self.assertFalse(r_not_ready.json()["ready"])
            self.assertEqual(r_not_ready.json()["dependencies"]["qdrant"]["status"], "error")

    def test_visual_embeddings_parquet_contract_validation(self) -> None:
        valid_vec = np.zeros(768, dtype=np.float32)
        valid_vec[0] = 1.0

        valid_tbl = pa.table(
            {
                "article_id": pa.array(["0108775015", "0108775044"], type=pa.string()),
                "encoder_model_id": pa.array(
                    ["Marqo/marqo-fashionSigLIP", "Marqo/marqo-fashionSigLIP"], type=pa.string()
                ),
                "visual_emb": pa.FixedSizeListArray.from_arrays(
                    pa.array(np.concatenate([valid_vec, valid_vec]), type=pa.float32()), 768
                ),
            }
        )
        ids, vecs, enc = validate_visual_embeddings_table(
            valid_tbl, expected_dim=768, expected_encoder_id="Marqo/marqo-fashionSigLIP"
        )
        self.assertEqual(ids, ["0108775015", "0108775044"])
        self.assertEqual(vecs.shape, (2, 768))
        self.assertEqual(enc, "Marqo/marqo-fashionSigLIP")

        # NaN vector rejected
        nan_vec = valid_vec.copy()
        nan_vec[10] = np.nan
        df_nan = pd.DataFrame(
            {
                "article_id": ["0108775015"],
                "encoder_model_id": ["Marqo/marqo-fashionSigLIP"],
                "visual_emb": [nan_vec.tolist()],
            }
        )
        with self.assertRaises(ValueError):
            validate_visual_embeddings_table(df_nan, expected_dim=768)

        # Wrong dim (!= 768) rejected
        df_dim = pd.DataFrame(
            {
                "article_id": ["0108775015"],
                "encoder_model_id": ["Marqo/marqo-fashionSigLIP"],
                "visual_emb": [np.ones(512, dtype=np.float32).tolist()],
            }
        )
        with self.assertRaises(ValueError):
            validate_visual_embeddings_table(df_dim, expected_dim=768)

        # Non-10-char article_id rejected
        df_bad_id = pd.DataFrame(
            {
                "article_id": ["108775015"],
                "encoder_model_id": ["Marqo/marqo-fashionSigLIP"],
                "visual_emb": [valid_vec.tolist()],
            }
        )
        with self.assertRaises(ValueError):
            validate_visual_embeddings_table(df_bad_id, expected_dim=768)


if __name__ == "__main__":
    unittest.main()
