"""Offline unit tests for the HTML/CSS/JS Web Storefront and its additive FastAPI endpoints."""

from __future__ import annotations

import os
import unittest
import uuid

from fastapi.testclient import TestClient
import pandas as pd

from src.backend.catalog_store import CatalogMemoryStore
from src.backend.main import app


class _InMemoryCartDB:
    """Minimal fake PostgresOLTPStore for offline cart & purchased-filter tests."""

    def __init__(self, user_id: str) -> None:
        self.user_id = user_id
        self.items: dict[str, int] = {"0108775015": 2}
        self.purchased_ids: set[str] = {"0108775015"}

    def get_purchased_article_ids(self, user_id: str) -> set[str]:
        return set(self.purchased_ids) if user_id == self.user_id else set()

    def _cart_dict(self, catalog_store: CatalogMemoryStore | None) -> dict:
        enriched = []
        for aid, qty in self.items.items():
            meta = (catalog_store.get_item(aid) if catalog_store else None) or {}
            price = float(meta.get("item_price", 0.0169))
            enriched.append(
                {
                    "article_id": aid,
                    "prod_name": str(meta.get("prod_name", "Strap top")),
                    "detector_class": str(meta.get("detector_class", "top")),
                    "colour_group_name": str(meta.get("colour_group_name", "Black")),
                    "image_rel_path": str(meta.get("image_rel_path", "010/0108775015.jpg")),
                    "quantity": qty,
                    "unit_price": price,
                    "subtotal": round(price * qty, 6),
                }
            )
        return {
            "user_id": self.user_id,
            "items": enriched,
            "total_items": sum(i["quantity"] for i in enriched),
            "total_amount": round(sum(i["subtotal"] for i in enriched), 6),
        }

    def set_cart_item_quantity(
        self,
        user_id: str,
        article_id: str,
        quantity: int,
        catalog_store: CatalogMemoryStore | None = None,
    ) -> dict:
        if quantity <= 0:
            self.items.pop(article_id, None)
        else:
            self.items[article_id] = int(quantity)
        return self._cart_dict(catalog_store)


def _sample_catalog() -> CatalogMemoryStore:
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
                "detail_desc": "Black jersey vest top",
                "image_rel_path": "010/0108775015.jpg",
                "item_price": 0.0169,
                "item_sales_1w": 150,
                "item_sales_4w": 520,
                "item_trend_ratio": 1.15,
            },
            {
                "article_id": "0706016001",
                "prod_name": "Mens Slim Trousers",
                "product_type_no": 272,
                "product_type_name": "Trousers",
                "colour_group_code": 9,
                "colour_group_name": "Black",
                "graphical_appearance_name": "Solid",
                "index_group_no": 3,
                "index_group_name": "Menswear",
                "garment_group_no": 1009,
                "detector_class": "pants",
                "detail_desc": "Tailored black trousers",
                "image_rel_path": "070/0706016001.jpg",
                "item_price": 0.0338,
                "item_sales_1w": 240,
                "item_sales_4w": 900,
                "item_trend_ratio": 1.06,
            },
        ]
    )
    return CatalogMemoryStore().load_from_memory(df)


class TestWebStorefrontAndAdditiveAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_skip = os.environ.get("SKIP_MODEL_LOAD")
        os.environ["SKIP_MODEL_LOAD"] = "1"
        self.user_id = str(uuid.uuid4())
        self.catalog = _sample_catalog()
        self.fake_db = _InMemoryCartDB(self.user_id)

        self._prev_catalog = getattr(app.state, "catalog_store", None)
        self._prev_pg = getattr(app.state, "pg_db", None)
        app.state.catalog_store = self.catalog
        app.state.pg_db = self.fake_db

    def tearDown(self) -> None:
        app.state.catalog_store = self._prev_catalog
        app.state.pg_db = self._prev_pg
        if self._prev_skip is None:
            os.environ.pop("SKIP_MODEL_LOAD", None)
        else:
            os.environ["SKIP_MODEL_LOAD"] = self._prev_skip

    def test_web_storefront_static_routes(self) -> None:
        with TestClient(app) as client:
            r_html = client.get("/")
            self.assertEqual(r_html.status_code, 200)
            self.assertIn("text/html", r_html.headers.get("content-type", ""))
            body = r_html.text
            self.assertIn('id="auth-screen"', body)
            self.assertIn('id="app-shell"', body)
            self.assertIn('id="view-for-you"', body)
            self.assertIn('id="view-visual-search"', body)
            self.assertIn('id="view-product"', body)
            self.assertIn('id="view-cart"', body)
            self.assertIn('id="view-orders"', body)
            # Ensure excluded admin/labeling tabs are not present
            self.assertNotIn("VN Streetwear Labeling", body)
            self.assertNotIn("Lakehouse & Streaming", body)
            # Visual search UI is image-only (no text description field)
            self.assertNotIn('id="visual-text-input"', body)
            self.assertNotIn("Mô tả thêm", body)

            r_css = client.get("/static/styles.css")
            self.assertEqual(r_css.status_code, 200)
            self.assertIn("--bg:", r_css.text)

            r_js = client.get("/static/app.js")
            self.assertEqual(r_js.status_code, 200)
            self.assertIn("/api/v1/visual-search", r_js.text)
            self.assertNotIn("visual-text-input", r_js.text)
            self.assertNotIn("text_query", r_js.text)

    def test_products_index_group_filter(self) -> None:
        with TestClient(app) as client:
            r = client.get("/api/v1/products", params={"index_group_name": "Menswear"})
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertEqual(data["total"], 1)
            self.assertEqual(data["items"][0]["article_id"], "0706016001")
            self.assertIn("index_groups", data["filters"])

    def test_patch_cart_item_quantity_update_and_delete(self) -> None:
        with TestClient(app) as client:
            r_upd = client.patch(
                "/api/v1/cart/items/0108775015",
                json={"user_id": self.user_id, "quantity": 5},
            )
            self.assertEqual(r_upd.status_code, 200)
            self.assertEqual(r_upd.json()["total_items"], 5)

            r_del = client.patch(
                "/api/v1/cart/items/0108775015",
                json={"user_id": self.user_id, "quantity": 0},
            )
            self.assertEqual(r_del.status_code, 200)
            self.assertEqual(r_del.json()["total_items"], 0)
            self.assertEqual(r_del.json()["items"], [])

    def test_sample_photos_endpoint_and_traversal_guard(self) -> None:
        with TestClient(app) as client:
            r_list = client.get("/api/v1/sample-photos", params={"limit": 4})
            self.assertEqual(r_list.status_code, 200)
            self.assertIn("items", r_list.json())

            r_bad = client.get("/api/v1/sample-photos/..%2F..%2FREADME.md")
            self.assertIn(r_bad.status_code, (400, 404))

    def test_recommend_demote_and_exclude_purchased_post_filter(self) -> None:
        from src.backend.recsys_service import HybridRecSysService

        prev_recsys = getattr(app.state, "recsys_service", None)
        app.state.recsys_service = HybridRecSysService(
            catalog_store=self.catalog,
            enable_lazy_redis=False,
        )
        try:
            with TestClient(app) as client:
                # 1. Default raw ranking includes purchased item
                r_all = client.get(
                    "/api/v1/recommend/demo_user_001",
                    params={"top_k": 10, "user_id": self.user_id},
                )
                self.assertEqual(r_all.status_code, 200)
                ids_all = [x["article_id"] for x in r_all.json()["recommendations"]]
                self.assertIn("0108775015", ids_all)

                # 2. Soft demotion puts fresh items first while keeping purchased item in the feed
                r_demote = client.get(
                    "/api/v1/recommend/demo_user_001",
                    params={"top_k": 10, "demote_purchased": True, "user_id": self.user_id},
                )
                self.assertEqual(r_demote.status_code, 200)
                ids_demote = [x["article_id"] for x in r_demote.json()["recommendations"]]
                self.assertEqual(ids_demote[0], "0706016001")
                self.assertIn("0108775015", ids_demote)

                # 3. Hard exclude removes purchased item completely
                r_fresh = client.get(
                    "/api/v1/recommend/demo_user_001",
                    params={"top_k": 10, "exclude_purchased": True, "user_id": self.user_id},
                )
                self.assertEqual(r_fresh.status_code, 200)
                ids_fresh = [x["article_id"] for x in r_fresh.json()["recommendations"]]
                self.assertNotIn("0108775015", ids_fresh)
                self.assertIn("0706016001", ids_fresh)
        finally:
            app.state.recsys_service = prev_recsys


if __name__ == "__main__":
    unittest.main()
