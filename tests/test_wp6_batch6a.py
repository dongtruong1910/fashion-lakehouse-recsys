"""Offline Unit & API Integration Tests for WP-6 Batch 6A (`TASK-SRV-01`: FastAPI Full Serving & OLTP).

Runs 100% offline without Docker or GPU (`SKIP_MODEL_LOAD=1`).
Covers all 8 mandatory test cases in Section 5 of `member2_wp6_backend_serving_brief.md`
plus product search, streaming KPI contract, and static image path-traversal protection.
"""

from __future__ import annotations

from datetime import datetime, timezone
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from PIL import Image

from scripts.benchmark_serving import resolve_benchmark_output_path, run_benchmark
from src.backend.catalog_store import CatalogMemoryStore
from src.backend.db_postgres import (
    DuplicateUsernameError,
    EmptyCartError,
    InvalidCredentialsError,
    UserNotFoundError,
    generate_access_token,
    hash_password,
    verify_password,
)
from src.backend.event_service import EventStreamingService
from src.backend.main import app
from src.backend.outfit_service import OutfitService
from src.backend.recsys_service import HybridRecSysService, TwoTowerUserONNXRunner
from src.backend.visual_service import VisualSearchRuntime, resolve_detector_weights_and_device
from src.contracts.schemas import (
    AttributePrediction,
    BoundingBoxDetection,
    PredictedAttributes,
    ScoredProductItem,
)
from src.recsys.feature_utils import age_to_bucket, build_online_candidate_features
from src.recsys.lgbm_ranker import FEATURE_COLUMNS, UnifiedLGBMRanker
from src.utils.config import PROJECT_ROOT
from src.utils.id_utils import normalize_article_id


def _make_sample_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(30, 40, 50)).save(buf, format="PNG")
    return buf.getvalue()


def _build_fake_catalog() -> CatalogMemoryStore:
    rows = [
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
            "detail_desc": "Black jersey vest top",
            "image_rel_path": "010/0108775015.jpg",
            "item_price": 0.0169,
            "item_sales_1w": 150,
            "item_sales_4w": 520,
            "item_trend_ratio": 1.15,
        },
        {
            "article_id": "0108775044",
            "prod_name": "White cotton tee",
            "product_type_no": 255,
            "product_type_name": "T-shirt",
            "colour_group_code": 10,
            "colour_group_name": "White",
            "graphical_appearance_name": "Solid",
            "index_group_no": 1,
            "index_group_name": "Ladieswear",
            "garment_group_no": 1002,
            "detector_class": "top",
            "detail_desc": "Classic white cotton t-shirt",
            "image_rel_path": "010/0108775044.jpg",
            "item_price": 0.0199,
            "item_sales_1w": 90,
            "item_sales_4w": 360,
            "item_trend_ratio": 0.99,
        },
        {
            "article_id": "0706016001",
            "prod_name": "Jade Skinny Jeans",
            "product_type_no": 272,
            "product_type_name": "Trousers",
            "colour_group_code": 9,
            "colour_group_name": "Black",
            "graphical_appearance_name": "Solid",
            "index_group_no": 2,
            "index_group_name": "Divided",
            "garment_group_no": 1009,
            "detector_class": "pants",
            "detail_desc": "High waist black trousers",
            "image_rel_path": "070/0706016001.jpg",
            "item_price": 0.0338,
            "item_sales_1w": 240,
            "item_sales_4w": 900,
            "item_trend_ratio": 1.06,
        },
        {
            "article_id": "0706016002",
            "prod_name": "Blue Straight Jeans",
            "product_type_no": 272,
            "product_type_name": "Trousers",
            "colour_group_code": 73,
            "colour_group_name": "Dark Blue",
            "graphical_appearance_name": "Denim",
            "index_group_no": 2,
            "index_group_name": "Divided",
            "garment_group_no": 1009,
            "detector_class": "pants",
            "detail_desc": "Straight dark blue denim",
            "image_rel_path": "070/0706016002.jpg",
            "item_price": 0.0355,
            "item_sales_1w": 180,
            "item_sales_4w": 710,
            "item_trend_ratio": 1.01,
        },
        {
            "article_id": "0706016003",
            "prod_name": "Beige Chinos",
            "product_type_no": 272,
            "product_type_name": "Trousers",
            "colour_group_code": 11,
            "colour_group_name": "Beige",
            "graphical_appearance_name": "Solid",
            "index_group_no": 3,
            "index_group_name": "Menswear",
            "garment_group_no": 1009,
            "detector_class": "pants",
            "detail_desc": "Relaxed beige chinos",
            "image_rel_path": "070/0706016003.jpg",
            "item_price": 0.0310,
            "item_sales_1w": 110,
            "item_sales_4w": 420,
            "item_trend_ratio": 1.04,
        },
        {
            "article_id": "0372860001",
            "prod_name": "Classic Sneaker",
            "product_type_no": 94,
            "product_type_name": "Sneakers",
            "colour_group_code": 10,
            "colour_group_name": "White",
            "graphical_appearance_name": "Solid",
            "index_group_no": 1,
            "index_group_name": "Ladieswear",
            "garment_group_no": 1020,
            "detector_class": "shoe",
            "detail_desc": "Everyday white sneakers",
            "image_rel_path": "037/0372860001.jpg",
            "item_price": 0.045,
            "item_sales_1w": 130,
            "item_sales_4w": 480,
            "item_trend_ratio": 1.07,
        },
        {
            "article_id": "0554450001",
            "prod_name": "Leather Crossbody Bag",
            "product_type_no": 66,
            "product_type_name": "Cross-body bag",
            "colour_group_code": 9,
            "colour_group_name": "Black",
            "graphical_appearance_name": "Solid",
            "index_group_no": 1,
            "index_group_name": "Ladieswear",
            "garment_group_no": 1019,
            "detector_class": "bag",
            "detail_desc": "Minimal black crossbody bag",
            "image_rel_path": "055/0554450001.jpg",
            "item_price": 0.029,
            "item_sales_1w": 75,
            "item_sales_4w": 260,
            "item_trend_ratio": 1.13,
        },
        {
            "article_id": "0610776002",
            "prod_name": "Tailored Wool Coat",
            "product_type_no": 263,
            "product_type_name": "Coat",
            "colour_group_code": 9,
            "colour_group_name": "Black",
            "graphical_appearance_name": "Solid",
            "index_group_no": 1,
            "index_group_name": "Ladieswear",
            "garment_group_no": 1007,
            "detector_class": "outerwear",
            "detail_desc": "Structured wool blend coat",
            "image_rel_path": "061/0610776002.jpg",
            "item_price": 0.089,
            "item_sales_1w": 160,
            "item_sales_4w": 400,
            "item_trend_ratio": 1.58,
        },
        {
            "article_id": "0685816001",
            "prod_name": "Pleated Midi Skirt",
            "product_type_no": 275,
            "product_type_name": "Skirt",
            "colour_group_code": 9,
            "colour_group_name": "Black",
            "graphical_appearance_name": "Solid",
            "index_group_no": 1,
            "index_group_name": "Ladieswear",
            "garment_group_no": 1012,
            "detector_class": "skirt",
            "detail_desc": "Flowy pleated midi skirt",
            "image_rel_path": "068/0685816001.jpg",
            "item_price": 0.039,
            "item_sales_1w": 85,
            "item_sales_4w": 290,
            "item_trend_ratio": 1.15,
        },
    ]
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(42)
    tt_mat = rng.standard_normal((len(df), 64)).astype(np.float32)
    # Give item 0 and item 1 distinct well-separated Two-Tower directions for personalization tests
    tt_mat[0] = np.zeros(64, dtype=np.float32)
    tt_mat[0, 0] = 1.0
    tt_mat[1] = np.zeros(64, dtype=np.float32)
    tt_mat[1, 1] = 1.0
    norms = np.linalg.norm(tt_mat, axis=1, keepdims=True)
    tt_mat = (tt_mat / np.maximum(norms, 1e-12)).astype(np.float32)
    return CatalogMemoryStore().load_from_memory(df, df["article_id"].tolist(), tt_mat)


class _FakeRedisPipeline:
    def __init__(self, redis_mock: "_FakeRedis") -> None:
        self._r = redis_mock
        self._ops: list[tuple[str, tuple]] = []

    def lpush(self, key: str, value: str) -> "_FakeRedisPipeline":
        self._ops.append(("lpush", (key, value)))
        return self

    def ltrim(self, key: str, start: int, end: int) -> "_FakeRedisPipeline":
        self._ops.append(("ltrim", (key, start, end)))
        return self

    def expire(self, key: str, ttl: int) -> "_FakeRedisPipeline":
        self._ops.append(("expire", (key, ttl)))
        return self

    def execute(self) -> list:
        results = []
        for op, args in self._ops:
            if op == "lpush":
                key, val = args
                lst = self._r.lists.setdefault(key, [])
                lst.insert(0, val)
                results.append(len(lst))
            elif op == "ltrim":
                key, start, end = args
                lst = self._r.lists.get(key, [])
                self._r.lists[key] = lst[start : end + 1]
                results.append(True)
            elif op == "expire":
                results.append(True)
        self._ops.clear()
        return results


class _FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.zsets: dict[str, dict[str, float]] = {}

    def ping(self) -> bool:
        return True

    def set(self, key: str, value: str, nx: bool = False, ex: int | None = None) -> bool:
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    def get(self, key: str) -> str | None:
        return self.kv.get(key)

    def pipeline(self, transaction: bool = True) -> _FakeRedisPipeline:
        return _FakeRedisPipeline(self)

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        lst = self.lists.get(key, [])
        return lst[start : end + 1] if end >= 0 else lst[start:]

    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.hashes.get(key, {}))

    def hset(self, key: str, mapping: dict[str, str] | None = None, **kwargs: str) -> int:
        target = self.hashes.setdefault(key, {})
        items = dict(mapping or {})
        items.update(kwargs)
        for k, v in items.items():
            target[str(k)] = str(v)
        return len(items)

    def zrevrange(self, key: str, start: int, end: int, withscores: bool = False) -> list:
        z = self.zsets.get(key, {})
        ordered = sorted(z.items(), key=lambda kv: (-kv[1], kv[0]))
        sliced = ordered[start : end + 1] if end >= 0 else ordered[start:]
        if withscores:
            return [(k, float(v)) for k, v in sliced]
        return [k for k, _ in sliced]


class _FakeInMemoryPostgresStore:
    """In-memory ACID-compatible fake mimicking `PostgresOLTPStore` including rollback semantics."""

    def __init__(self) -> None:
        self.users_by_name: dict[str, dict] = {}
        self.users_by_id: dict[str, dict] = {}
        self.carts: dict[str, dict[str, dict]] = {}
        self.orders: dict[str, list[dict]] = {}
        self.rollback_count: int = 0

    def check_ready(self) -> dict:
        return {"status": "ok", "host": "mock", "port": 5432, "db": "fashion_app"}

    def register_user(self, username: str, password: str, age: int | None = 25) -> dict:
        clean = username.strip()
        if clean in self.users_by_name:
            raise DuplicateUsernameError(f"Username '{clean}' already exists.")
        uid = str(uuid.uuid4())
        cid = f"demo_{uuid.uuid4().hex[:12]}"
        bucket = age_to_bucket(age)
        rec = {
            "user_id": uid,
            "username": clean,
            "password_hash": hash_password(password),
            "customer_id": cid,
            "age": age,
            "age_bucket": bucket,
        }
        self.users_by_name[clean] = rec
        self.users_by_id[uid] = rec
        return {
            "user_id": uid,
            "username": clean,
            "customer_id": cid,
            "age": age,
            "age_bucket": bucket,
            "access_token": generate_access_token(uid, cid),
        }

    def authenticate_user(self, username: str, password: str) -> dict:
        rec = self.users_by_name.get(username.strip())
        if rec is None or not verify_password(password, rec["password_hash"]):
            raise InvalidCredentialsError("Invalid username or password.")
        return {
            "user_id": rec["user_id"],
            "username": rec["username"],
            "customer_id": rec["customer_id"],
            "age": rec["age"],
            "age_bucket": rec["age_bucket"],
            "access_token": generate_access_token(rec["user_id"], rec["customer_id"]),
        }

    def _build_cart(self, user_id: str, catalog_store: CatalogMemoryStore | None) -> dict:
        user_cart = self.carts.get(user_id, {})
        items = []
        for aid, entry in user_cart.items():
            meta = catalog_store.get_item(aid) if catalog_store else {}
            meta = meta or {}
            qty = int(entry["quantity"])
            price = round(float(entry["unit_price"]), 6)
            items.append(
                {
                    "article_id": aid,
                    "prod_name": str(meta.get("prod_name", "")),
                    "detector_class": str(meta.get("detector_class", "other")),
                    "colour_group_name": str(meta.get("colour_group_name", "")),
                    "image_rel_path": str(meta.get("image_rel_path", "")),
                    "quantity": qty,
                    "unit_price": price,
                    "subtotal": round(qty * price, 6),
                }
            )
        return {
            "user_id": user_id,
            "items": items,
            "total_items": sum(i["quantity"] for i in items),
            "total_amount": round(sum(i["subtotal"] for i in items), 6),
        }

    def get_cart(self, user_id: str, catalog_store: CatalogMemoryStore | None = None) -> dict:
        return self._build_cart(user_id, catalog_store)

    def upsert_cart_item(
        self,
        user_id: str,
        article_id: str,
        quantity: int,
        unit_price: float,
        catalog_store: CatalogMemoryStore | None = None,
    ) -> tuple[dict, str]:
        u = self.users_by_id.get(user_id)
        if u is None:
            raise UserNotFoundError(f"User '{user_id}' not found.")
        aid = normalize_article_id(article_id)
        c = self.carts.setdefault(user_id, {})
        if aid in c:
            c[aid]["quantity"] += int(quantity)
            c[aid]["unit_price"] = float(unit_price)
        else:
            c[aid] = {"quantity": int(quantity), "unit_price": float(unit_price)}
        return self._build_cart(user_id, catalog_store), u["customer_id"]

    def remove_cart_item(
        self, user_id: str, article_id: str, catalog_store: CatalogMemoryStore | None = None
    ) -> dict:
        aid = normalize_article_id(article_id)
        self.carts.get(user_id, {}).pop(aid, None)
        return self._build_cart(user_id, catalog_store)

    def create_order_from_cart(
        self,
        user_id: str,
        sales_channel_id: int = 2,
        catalog_store: CatalogMemoryStore | None = None,
        after_order_insert_hook=None,
    ) -> tuple[dict, str]:
        u = self.users_by_id.get(user_id)
        if u is None:
            raise UserNotFoundError(f"User '{user_id}' not found.")
        cart_snapshot = {k: dict(v) for k, v in self.carts.get(user_id, {}).items()}
        orders_snapshot = list(self.orders.get(user_id, []))
        if not cart_snapshot:
            raise EmptyCartError("Cart is empty.")
        try:
            cart = self._build_cart(user_id, catalog_store)
            order = {
                "order_id": str(uuid.uuid4()),
                "user_id": user_id,
                "total_amount": cart["total_amount"],
                "sales_channel_id": sales_channel_id,
                "status": "PAID",
                "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "items": cart["items"],
            }
            self.orders.setdefault(user_id, []).insert(0, order)
            if after_order_insert_hook is not None:
                after_order_insert_hook()
            self.carts[user_id] = {}
            return order, u["customer_id"]
        except Exception:
            # ACID rollback restores cart & orders state identically
            self.carts[user_id] = cart_snapshot
            self.orders[user_id] = orders_snapshot
            self.rollback_count += 1
            raise

    def list_orders(self, user_id: str, catalog_store: CatalogMemoryStore | None = None) -> dict:
        return {"user_id": user_id, "orders": list(self.orders.get(user_id, []))}


class TestWP6Batch6AFastAPIServing(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_skip = os.environ.get("SKIP_MODEL_LOAD")
        os.environ["SKIP_MODEL_LOAD"] = "1"
        self.catalog = _build_fake_catalog()
        self.fake_redis = _FakeRedis()
        self.fake_pg = _FakeInMemoryPostgresStore()

        # Reset app.state cleanly before each test
        for attr in ("catalog_store", "visual_service", "recsys_service", "outfit_service", "event_service", "pg_db"):
            setattr(app.state, attr, None)

    def tearDown(self) -> None:
        if self._prev_skip is None:
            os.environ.pop("SKIP_MODEL_LOAD", None)
        else:
            os.environ["SKIP_MODEL_LOAD"] = self._prev_skip
        for attr in ("catalog_store", "visual_service", "recsys_service", "outfit_service", "event_service", "pg_db"):
            setattr(app.state, attr, None)

    # 1. Health & Ready Contract
    def test_health_and_ready_endpoints_contract(self) -> None:
        class _FakeQdrantClient:
            def get_collection(self, name: str):
                class _Info:
                    points_count = 105099
                    status = "green"

                return _Info()

        class _FakeStore:
            collection_name = "hm_products"
            client = _FakeQdrantClient()

        class _FakeKafka:
            _closed = False

            class _Meta:
                def brokers(self):
                    return {object()}

            _metadata = _Meta()

            def bootstrap_connected(self) -> bool:
                # Simulates idle kafka-python-ng producer whose bootstrap socket closed after metadata fetch
                return False

        app.state.catalog_store = self.catalog
        app.state.pg_db = self.fake_pg
        app.state.event_service = EventStreamingService(
            redis_client=self.fake_redis, kafka_producer=_FakeKafka(), enable_lazy_connect=False
        )
        app.state.recsys_service = HybridRecSysService(
            catalog_store=self.catalog, redis_client=self.fake_redis, enable_lazy_redis=False
        )
        app.state.visual_service = VisualSearchRuntime(
            store=_FakeStore(),
            recsys_service=app.state.recsys_service,
            catalog_store=self.catalog,
            full_mode=True,
            device="cpu",
        )

        with TestClient(app) as client:
            r_h = client.get("/health")
            self.assertEqual(r_h.status_code, 200)
            self.assertEqual(r_h.json()["status"], "alive")
            self.assertEqual(r_h.json()["version"], "1.0.0")
            self.assertEqual(r_h.json()["mode"], "production_serving")

            r_r = client.get("/ready")
            self.assertEqual(r_r.status_code, 200)
            body = r_r.json()
            self.assertTrue(body["ready"])
            deps = body["dependencies"]
            for key in ("postgres", "qdrant", "redis", "kafka", "models"):
                self.assertIn(key, deps)
            self.assertEqual(deps["postgres"]["status"], "ok")
            self.assertEqual(deps["qdrant"]["status"], "ok")
            self.assertEqual(deps["redis"]["status"], "ok")
            self.assertEqual(deps["kafka"]["status"], "ok")
            self.assertEqual(deps["models"]["catalog_items_count"], self.catalog.num_items)
            self.assertTrue(deps["models"]["yolo"]["weights"].startswith("models/"))

    # 2. Full 3-Stage Visual Search + Stage 3.5 + Beta Personalization
    def test_visual_search_full_3stage_and_beta_personalization(self) -> None:
        class _MockDetector:
            weights_path = "models/yolo11m_fashion_best.pt"
            device = "cpu"
            _model = object()

            def detect(self, image: Image.Image) -> list[BoundingBoxDetection]:
                return [
                    BoundingBoxDetection(
                        box_id=0,
                        detector_class="top",
                        confidence=0.95,
                        bbox_xyxy=(10.0, 10.0, 110.0, 110.0),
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

        class _MockAttrRunner:
            _session = object()
            selected_alpha = 0.7
            selected_rerank_weights = {
                "vis": 0.3,
                "metric": 0.7,
                "product_type": 0.35,
                "colour": 0.22,
                "pattern": 0.06,
                "index_group": 0.02,
            }
            label_to_idx = {
                "product_type": {"Vest top": 0, "T-shirt": 1},
                "colour": {"Black": 0, "White": 1},
                "pattern": {"Solid": 0},
                "index_group": {"Ladieswear": 0},
            }

            def predict_batch(self, embs: np.ndarray) -> dict[str, np.ndarray]:
                n = embs.shape[0]
                p_type = np.tile(np.array([[0.85, 0.15]], dtype=np.float32), (n, 1))
                p_col = np.tile(np.array([[0.80, 0.20]], dtype=np.float32), (n, 1))
                p_pat = np.ones((n, 1), dtype=np.float32)
                p_idx = np.ones((n, 1), dtype=np.float32)
                return {
                    "probs_product_type": p_type,
                    "probs_colour": p_col,
                    "probs_pattern": p_pat,
                    "probs_index_group": p_idx,
                    "refined_emb": embs.astype(np.float32),
                }

            def predict_top1_attributes(self, single_probs: dict[str, np.ndarray]) -> PredictedAttributes:
                return PredictedAttributes(
                    product_type=AttributePrediction(label="Vest top", confidence=0.85),
                    colour=AttributePrediction(label="Black", confidence=0.80),
                    pattern=AttributePrediction(label="Solid", confidence=1.0),
                    index_group=AttributePrediction(label="Ladieswear", confidence=1.0),
                )

        class _MockQdrantStore:
            collection_name = "hm_products"

            def search_visual_with_vectors(self, query_vector, top_k=50, **kwargs):
                items = [
                    ScoredProductItem(
                        article_id="0108775015",
                        prod_name="Strap top",
                        product_type_name="Vest top",
                        colour_group_name="Black",
                        detector_class="top",
                        price=0.0169,
                        image_rel_path="010/0108775015.jpg",
                        final_score=0.90,
                        visual_similarity=0.90,
                        candidate_sources=["qdrant_visual_search"],
                        graphical_appearance_name="Solid",
                        index_group_name="Ladieswear",
                    ),
                    ScoredProductItem(
                        article_id="0108775044",
                        prod_name="White cotton tee",
                        product_type_name="T-shirt",
                        colour_group_name="White",
                        detector_class="top",
                        price=0.0199,
                        image_rel_path="010/0108775044.jpg",
                        final_score=0.90,
                        visual_similarity=0.90,
                        candidate_sources=["qdrant_visual_search"],
                        graphical_appearance_name="Solid",
                        index_group_name="Ladieswear",
                    ),
                ]
                vecs = np.zeros((2, 768), dtype=np.float32)
                vecs[0, 0] = 1.0
                vecs[1, 0] = 0.99
                vecs[1, 1] = 0.14
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
                return items, vecs

        class _MockRecSys:
            def get_user_embedding(self, customer_id: str):
                # User prefers item 0 (`0108775015`, axis 0) over item 1 (`0108775044`, axis 1)
                u = np.zeros(64, dtype=np.float32)
                u[0] = 1.0
                return u, ["0108775015"], {}

            def get_model_status(self):
                return {"two_tower_user": {"loaded": True}, "lgbm_ranker": {"loaded": True}}

        app.state.catalog_store = self.catalog
        app.state.recsys_service = _MockRecSys()
        app.state.visual_service = VisualSearchRuntime(
            store=_MockQdrantStore(),
            embedder=_MockEmbedder(),
            detector=_MockDetector(),
            attr_runner=_MockAttrRunner(),
            recsys_service=app.state.recsys_service,
            catalog_store=self.catalog,
            full_mode=True,
            device="cpu",
        )

        png_bytes = _make_sample_png()
        with TestClient(app) as client:
            r_no_cust = client.post(
                "/api/v1/visual-search",
                data={"top_k": "2"},
                files={"image": ("q.png", png_bytes, "image/png")},
            )
            self.assertEqual(r_no_cust.status_code, 200)
            body_no_cust = r_no_cust.json()
            self.assertEqual(len(body_no_cust["detections"]), 1)
            self.assertEqual(body_no_cust["detections"][0]["detector_class"], "top")
            self.assertIsNotNone(body_no_cust["predicted_attributes"])
            self.assertEqual(body_no_cust["predicted_attributes"]["product_type"]["label"], "Vest top")
            self.assertIsNotNone(body_no_cust["results"][0]["metric_similarity"])
            self.assertIsNone(body_no_cust["results"][0]["personalization_score"])
            base_score_0 = body_no_cust["results"][0]["final_score"]

            r_cust = client.post(
                "/api/v1/visual-search",
                data={"top_k": "2", "customer_id": "demo_user001", "beta": "0.05"},
                files={"image": ("q.png", png_bytes, "image/png")},
            )
            self.assertEqual(r_cust.status_code, 200)
            body_cust = r_cust.json()
            self.assertIsNotNone(body_cust["results"][0]["personalization_score"])
            self.assertGreater(body_cust["results"][0]["final_score"], base_score_0)
            self.assertIn("Personalization", body_cust["results"][0]["explanation"])

    # 3. CPU Fallback Selects .pt Instead of FP16 ONNX
    def test_visual_search_cpu_fallback_uses_pt_not_fp16_onnx(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            weights_path, device, is_onnx_cuda = resolve_detector_weights_and_device()
            self.assertEqual(device, "cpu")
            self.assertFalse(is_onnx_cuda)
            self.assertTrue(str(weights_path).endswith("yolo11m_fashion_best.pt"))

            rt = VisualSearchRuntime(store=object(), full_mode=True)
            self.assertEqual(rt.detector_device, "cpu")
            self.assertTrue(str(rt.detector_weights_path).endswith("yolo11m_fashion_best.pt"))

    # 4. Feature Builder (24 FEATURE_COLUMNS) & LightGBM Scoring
    def test_recsys_feature_builder_24_cols_and_lgbm_scoring(self) -> None:
        cands = ["0108775015", "0706016001", "0372860001"]
        df_warm = build_online_candidate_features(
            candidate_ids=cands,
            catalog_store=self.catalog,
            recent_article_ids=["0108775015", "0108775044"],
            user_profile={"age": "24", "avg_price": "0.025", "online_ratio": "0.85"},
            source_ranks={
                "repurchase": {"0108775015": 1},
                "cooc": {"0706016001": 1},
                "twotower": {"0372860001": 1},
            },
            tt_scores={"0108775015": 0.65, "0706016001": 0.42, "0372860001": 0.51},
        )
        self.assertEqual(list(df_warm.columns), list(FEATURE_COLUMNS))
        self.assertEqual(df_warm.shape, (3, 24))
        self.assertFalse(df_warm.isna().any().any())
        self.assertTrue(np.isfinite(df_warm.to_numpy(dtype=np.float64)).all())
        self.assertEqual(int(df_warm.loc[0, "user_item_purchase_cnt"]), 1)
        self.assertEqual(int(df_warm.loc[0, "days_since_last_buy_item"]), 0)

        df_cold = build_online_candidate_features(
            candidate_ids=cands,
            catalog_store=self.catalog,
            recent_article_ids=[],
            user_profile={},
        )
        self.assertEqual(list(df_cold.columns), list(FEATURE_COLUMNS))
        self.assertFalse(df_cold.isna().any().any())
        self.assertTrue(np.isfinite(df_cold.to_numpy(dtype=np.float64)).all())

        lgbm_path = PROJECT_ROOT / "models" / "lgbm_ranker.txt"
        if lgbm_path.exists():
            ranker = UnifiedLGBMRanker(model_path=lgbm_path)
            ranker.load()
            scores_warm = ranker.predict_scores(df_warm)
            scores_cold = ranker.predict_scores(df_cold)
            self.assertEqual(scores_warm.shape, (3,))
            self.assertEqual(scores_cold.shape, (3,))
            self.assertTrue(np.isfinite(scores_warm).all())
            self.assertTrue(np.isfinite(scores_cold).all())

    # 5. TwoTowerUserONNXRunner Normal & Empty History
    def test_two_tower_user_onnx_runner_normal_and_empty(self) -> None:
        onnx_path = PROJECT_ROOT / "models" / "two_tower_user.onnx"
        meta_path = PROJECT_ROOT / "models" / "two_tower_user.meta.json"
        if not onnx_path.exists() or not meta_path.exists():
            self.skipTest("models/two_tower_user.onnx not present on disk.")

        runner = TwoTowerUserONNXRunner(onnx_path=onnx_path, meta_path=meta_path)
        runner.load()

        emb_normal = runner.encode_user(
            recent_article_ids=["0108775015", "0706016001", "0372860001", "0554450001", "0610776002"],
            catalog_store=self.catalog,
            age_bucket="23-30",
        )
        self.assertEqual(emb_normal.shape, (64,))
        self.assertTrue(np.isfinite(emb_normal).all())
        self.assertAlmostEqual(float(np.linalg.norm(emb_normal)), 1.0, places=4)

        emb_empty = runner.encode_user(
            recent_article_ids=[],
            catalog_store=self.catalog,
            age_bucket=None,
        )
        self.assertEqual(emb_empty.shape, (64,))
        self.assertTrue(np.isfinite(emb_empty).all())
        self.assertAlmostEqual(float(np.linalg.norm(emb_empty)), 1.0, places=4)
        runner.unload()

    # 6. Outfit Endpoint Cross-Category & Diversity
    def test_outfit_endpoint_enforces_cross_category_and_diversity(self) -> None:
        # Inject cooc_outfit containing same-class item (`top`) and 3 `pants` items to verify filtering + cap=2
        self.fake_redis.zsets["item:0108775015:cooc_outfit"] = {
            "0108775044": 9.9,  # same class 'top' -> MUST be rejected
            "0706016001": 5.0,  # pants #1
            "0706016002": 4.5,  # pants #2
            "0706016003": 4.0,  # pants #3 -> MUST be capped to max 2 per class
            "0372860001": 3.5,  # shoe
        }
        app.state.catalog_store = self.catalog
        app.state.outfit_service = OutfitService(
            catalog_store=self.catalog,
            redis_client=self.fake_redis,
            max_per_class=2,
            enable_lazy_redis=False,
        )

        with TestClient(app) as client:
            r = client.get("/api/v1/outfit/0108775015", params={"top_k": 5})
            self.assertEqual(r.status_code, 200)
            items = r.json()
            self.assertGreaterEqual(len(items), 4)
            classes = [it["detector_class"] for it in items]
            self.assertNotIn("top", classes)
            self.assertLessEqual(classes.count("pants"), 2)
            allowed = {"pants", "shorts", "skirt", "outerwear", "shoe", "bag"}
            self.assertTrue(set(classes).issubset(allowed))

            r_404 = client.get("/api/v1/outfit/9999999999")
            self.assertEqual(r_404.status_code, 404)

    # 7. Events Endpoint Idempotency & Kafka Graceful Degradation
    def test_events_endpoint_idempotent_redis_and_kafka_graceful(self) -> None:
        class _BrokenKafkaProducer:
            def send(self, *args, **kwargs):
                raise RuntimeError("Kafka broker unavailable")

            def bootstrap_connected(self) -> bool:
                return False

        app.state.catalog_store = self.catalog
        app.state.event_service = EventStreamingService(
            redis_client=self.fake_redis,
            kafka_producer=_BrokenKafkaProducer(),
            enable_lazy_connect=False,
        )

        ev_id = str(uuid.uuid4())
        payload = {
            "event_id": ev_id,
            "event_time": "2026-11-29T12:00:00Z",
            "ingest_time": "2026-11-29T12:00:00Z",
            "customer_id": "demo_stream01",
            "article_id": "0108775015",
            "event_type": "click",
            "source": "ui",
            "price": 0.0169,
            "sales_channel_id": 2,
            "original_t_dat": None,
            "dwell_time_ms": 4200,
        }
        with TestClient(app) as client:
            r1 = client.post("/api/v1/events", json=payload)
            self.assertEqual(r1.status_code, 200)
            b1 = r1.json()
            self.assertEqual(b1["status"], "accepted")
            self.assertTrue(b1["persisted_redis"])
            self.assertTrue(b1["deduplicated_new"])
            self.assertFalse(b1["published_kafka"])

            r2 = client.post("/api/v1/events", json=payload)
            self.assertEqual(r2.status_code, 200)
            b2 = r2.json()
            self.assertTrue(b2["persisted_redis"])
            self.assertFalse(b2["deduplicated_new"])
            self.assertFalse(b2["published_kafka"])
            self.assertEqual(self.fake_redis.lists["user:demo_stream01:recent"], ["0108775015"])

    # 8. OLTP Auth, Cart, Orders, ACID Rollback & Smoke Benchmark Isolation
    def test_oltp_auth_cart_orders_acid_rollback_and_smoke_benchmark(self) -> None:
        app.state.catalog_store = self.catalog
        app.state.pg_db = self.fake_pg
        app.state.event_service = EventStreamingService(
            redis_client=self.fake_redis, enable_lazy_connect=False
        )

        with TestClient(app) as client:
            # Register -> 201, Duplicate -> 409
            r_reg = client.post(
                "/api/v1/auth/register",
                json={"username": "minh_demo", "password": "secret123", "age": 22},
            )
            self.assertEqual(r_reg.status_code, 201)
            auth = r_reg.json()
            self.assertEqual(auth["age_bucket"], "16-22")
            self.assertTrue(auth["customer_id"].startswith("demo_"))

            r_dup = client.post(
                "/api/v1/auth/register",
                json={"username": "minh_demo", "password": "secret123", "age": 22},
            )
            self.assertEqual(r_dup.status_code, 409)

            # Login -> 200, Wrong password -> 401
            r_login = client.post(
                "/api/v1/auth/login",
                json={"username": "minh_demo", "password": "secret123"},
            )
            self.assertEqual(r_login.status_code, 200)
            self.assertEqual(r_login.json()["user_id"], auth["user_id"])

            r_bad = client.post(
                "/api/v1/auth/login",
                json={"username": "minh_demo", "password": "wrong_password"},
            )
            self.assertEqual(r_bad.status_code, 401)

            uid = auth["user_id"]
            cid = auth["customer_id"]
            # Profile synced to Redis for cold-start age_bucket personalization
            self.assertEqual(self.fake_redis.hashes.get(f"user:{cid}:profile", {}).get("age_bucket"), "16-22")

            # Add two items, delete one via DELETE /api/v1/cart/items/{article_id}
            r_c1 = client.post(
                "/api/v1/cart/items",
                json={"user_id": uid, "article_id": "0108775015", "quantity": 2},
            )
            self.assertEqual(r_c1.status_code, 200)
            self.assertEqual(r_c1.json()["total_items"], 2)
            self.assertIn("0108775015", self.fake_redis.lists.get(f"user:{cid}:recent", []))

            r_c2 = client.post(
                "/api/v1/cart/items",
                json={"user_id": uid, "article_id": "0706016001", "quantity": 1},
            )
            self.assertEqual(r_c2.status_code, 200)
            self.assertEqual(r_c2.json()["total_items"], 3)

            r_del = client.delete("/api/v1/cart/items/0706016001", params={"user_id": uid})
            self.assertEqual(r_del.status_code, 200)
            self.assertEqual(r_del.json()["total_items"], 2)
            self.assertEqual([i["article_id"] for i in r_del.json()["items"]], ["0108775015"])

            # Trigger mid-transaction failure -> ACID rollback preserves cart intact
            def _boom() -> None:
                raise RuntimeError("Simulated DB crash before clearing cart")

            with self.assertRaises(RuntimeError):
                self.fake_pg.create_order_from_cart(
                    user_id=uid,
                    sales_channel_id=2,
                    catalog_store=self.catalog,
                    after_order_insert_hook=_boom,
                )
            self.assertEqual(self.fake_pg.rollback_count, 1)
            r_cart_after_rb = client.get("/api/v1/cart", params={"user_id": uid})
            self.assertEqual(r_cart_after_rb.json()["total_items"], 2)

            # Normal order creation -> 201, cart cleared, order persisted
            r_ord = client.post(
                "/api/v1/orders",
                json={"user_id": uid, "sales_channel_id": 2},
            )
            self.assertEqual(r_ord.status_code, 201)
            self.assertEqual(r_ord.json()["status"], "PAID")
            self.assertEqual(len(r_ord.json()["items"]), 1)

            r_cart_empty = client.get("/api/v1/cart", params={"user_id": uid})
            self.assertEqual(r_cart_empty.json()["total_items"], 0)

            r_orders = client.get("/api/v1/orders", params={"user_id": uid})
            self.assertEqual(r_orders.status_code, 200)
            self.assertEqual(len(r_orders.json()["orders"]), 1)

        # Smoke benchmark isolation check (Finding A03)
        prod_path = resolve_benchmark_output_path(smoke_test=False)
        smoke_path = resolve_benchmark_output_path(smoke_test=True)
        self.assertIn("lakehouse_smoke", str(smoke_path))
        self.assertNotEqual(prod_path, smoke_path)
        with self.assertRaises(ValueError):
            resolve_benchmark_output_path(smoke_test=True, output_override=str(prod_path))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_out = Path(tmpdir) / "smoke_bench.json"
            bench = run_benchmark(num_requests=2, warmup=1, smoke_test=True, output_override=str(tmp_out))
            self.assertTrue(tmp_out.exists())
            self.assertTrue(bench["smoke_test"])
            for ep in ("visual_search", "recommend", "outfit", "events"):
                self.assertIn(ep, bench["endpoints"])

    # 9. Extra Contract Checks: Products, Streaming Metrics & Image Path Traversal Security
    def test_products_streaming_metrics_and_image_security(self) -> None:
        app.state.catalog_store = self.catalog
        app.state.event_service = EventStreamingService(
            redis_client=self.fake_redis, enable_lazy_connect=False
        )

        with TestClient(app) as client:
            r_prod = client.get("/api/v1/products", params={"detector_class": "top", "sort_by": "popular"})
            self.assertEqual(r_prod.status_code, 200)
            pb = r_prod.json()
            self.assertEqual(pb["total"], 2)
            self.assertIn("detector_classes", pb["filters"])
            self.assertIn("detail_desc", pb["items"][0])

            r_det = client.get("/api/v1/products/0108775015")
            self.assertEqual(r_det.status_code, 200)
            self.assertEqual(r_det.json()["prod_name"], "Strap top")

            # Streaming metrics when empty -> clean no_live_stream_yet (no fabricated numbers)
            r_empty_m = client.get("/api/v1/metrics/streaming")
            self.assertEqual(r_empty_m.status_code, 200)
            self.assertEqual(r_empty_m.json()["status"], "no_live_stream_yet")

            # Streaming metrics when populated -> live + enriched trending_15m
            self.fake_redis.hashes["metrics:streaming:kpi"] = {
                "events_per_sec": "48.2",
                "online_share": "0.72",
                "total_events_processed": "2400",
                "p50_latency_ms": "420.5",
                "p95_latency_ms": "890.1",
                "last_updated": "2026-11-29T10:15:05Z",
            }
            self.fake_redis.kv["trend:15m:version"] = "2026-11-29T10:15:00Z"
            self.fake_redis.zsets["trend:15m"] = {"0706016001": 42.0}
            r_live_m = client.get("/api/v1/metrics/streaming")
            self.assertEqual(r_live_m.status_code, 200)
            mb = r_live_m.json()
            self.assertEqual(mb["status"], "live")
            self.assertEqual(mb["trending_15m"][0]["article_id"], "0706016001")
            self.assertEqual(mb["trending_15m"][0]["prod_name"], "Jade Skinny Jeans")

            # Valid image serving -> 200 image/jpeg, path traversal -> blocked
            with tempfile.TemporaryDirectory() as img_root:
                sub = Path(img_root) / "010"
                sub.mkdir(parents=True, exist_ok=True)
                img_file = sub / "0108775015.jpg"
                Image.new("RGB", (32, 32), color=(20, 30, 40)).save(img_file, format="JPEG")
                with patch(
                    "src.backend.main.get_paths_config",
                    return_value={"raw": {"images_dir": str(img_root)}},
                ):
                    r_ok_img = client.get("/api/v1/images/010/0108775015.jpg")
                    self.assertEqual(r_ok_img.status_code, 200)
                    self.assertEqual(r_ok_img.headers["content-type"], "image/jpeg")

                    r_miss_img = client.get("/api/v1/images/010/9999999999.jpg")
                    self.assertEqual(r_miss_img.status_code, 404)

                    r_trav = client.get("/api/v1/images/..%2F..%2Fpyproject.toml")
                    self.assertIn(r_trav.status_code, (400, 404))


if __name__ == "__main__":
    unittest.main()
