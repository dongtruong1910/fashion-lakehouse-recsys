"""Offline contract tests for the WP-6 Streamlit frontend."""

from __future__ import annotations

import csv
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image
import httpx

from src.contracts.schemas import FashionEvent
from src.frontend.api_client import HttpBackendClient, MockBackendClient
from src.frontend.components.bbox_drawer import draw_bounding_boxes
from src.frontend.components.image_helper import load_product_image
from src.frontend.tabs.tab4_vn_labeling import create_smoke_pool, save_ratings_csv


class TestWP6Batch6B(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.client = MockBackendClient(
            catalog_parquet=str(Path(self.tmp.name) / "missing_catalog.parquet"),
            state={},
        )

    def test_app_imports_without_repository_on_pythonpath(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "src/frontend/app.py"
        result = subprocess.run(
            [sys.executable, "-I", "-c",
             "import runpy, sys; runpy.run_path(sys.argv[1], run_name='startup_check')",
             str(app_path)],
            cwd=self.tmp.name,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_mock_client_auth_cart_orders_full_flow(self) -> None:
        user = self.client.register("demo_new_user", "secret123", 25)
        self.assertEqual(self.client.login("demo_new_user", "secret123")["user_id"], user["user_id"])
        products = self.client.list_products(page_size=2)["items"]
        for product in products:
            self.client.add_to_cart(user["user_id"], product["article_id"])
        self.assertEqual(self.client.get_cart(user["user_id"])["total_items"], 2)
        order = self.client.create_order(user["user_id"])
        self.assertEqual(order["status"], "PAID")
        self.assertEqual(self.client.get_cart(user["user_id"])["items"], [])
        self.assertEqual(self.client.list_orders(user["user_id"])["orders"][0]["order_id"], order["order_id"])

    def test_mock_client_realtime_event_updates_recommendations(self) -> None:
        user = self.client.register("demo_realtime", "secret123", 27)
        product = self.client.list_products(page_size=1)["items"][0]
        aid = product["article_id"]
        self.client.record_event(user["customer_id"], aid, "click")
        event = self.client.record_event(user["customer_id"], aid, "view", dwell_time_ms=1200)
        self.assertEqual(event["status"], "accepted")
        response = self.client.recommend(user["customer_id"], top_k=12)
        self.assertEqual(response["recent_session_items"][0], aid)
        self.assertEqual(len(response["recommendations"]), 12)
        self.assertTrue(all("final_score" in item for item in response["recommendations"]))

    def test_mock_client_visual_search_and_outfit_cross_category(self) -> None:
        buffer = BytesIO()
        Image.new("RGB", (80, 80), "navy").save(buffer, format="JPEG")
        result = self.client.visual_search(image_bytes=buffer.getvalue(), text_query="black oversized top", top_k=12)
        self.assertGreaterEqual(len(result["detections"]), 2)
        self.assertEqual(len(result["results"]), 12)
        self.assertIn("product_type", result["predicted_attributes"])
        source = result["results"][0]
        outfit = self.client.get_outfit(source["article_id"], top_k=6)
        self.assertTrue(outfit)
        self.assertTrue(all(item["detector_class"] != source["detector_class"] for item in outfit))

    def test_bbox_drawer_renders_highlighted_boxes_valid_image(self) -> None:
        source = Image.new("RGB", (300, 300), "white")
        detections = [
            {"box_id": 0, "bbox_xyxy": [0.1, 0.1, 0.5, 0.6], "detector_class": "top", "confidence": 0.94},
            {"box_id": 1, "bbox_xyxy": [100, 120, 250, 270], "detector_class": "pants", "confidence": 0.91},
        ]
        rendered = draw_bounding_boxes(source, detections, selected_box_id=1)
        self.assertEqual(rendered.size, source.size)
        self.assertNotEqual(rendered.getpixel((100, 120)), source.getpixel((100, 120)))

    def test_image_helper_placeholder_fallback_when_file_missing(self) -> None:
        result = load_product_image({
            "article_id": "0000000001",
            "prod_name": "Missing image",
            "detector_class": "top",
            "colour_group_name": "Black",
            "image_rel_path": "missing/0000000001.jpg",
        })
        self.assertIsInstance(result, Image.Image)
        self.assertGreater(result.width, 0)

    def test_tab4_labeling_csv_export_compatible_with_vn_pooled_eval(self) -> None:
        root = Path(self.tmp.name)
        pool_path = create_smoke_pool(root / "vn_ui_demo")
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
        ratings = {}
        for query in pool["queries"]:
            for index, item in enumerate(query["blind_candidates"]):
                ratings[(query["query_id"], item["article_id"])] = index % 4
        rater_a = save_ratings_csv(pool, ratings, root / "rater_a.csv")
        rater_b = save_ratings_csv(pool, ratings, root / "rater_b.csv")
        with rater_a.open(encoding="utf-8", newline="") as stream:
            self.assertEqual(len(csv.DictReader(stream).fieldnames or []), 9)
        try:
            from src.cv.vn_pooled_eval import score_vn_blind_ratings
        except ImportError as exc:
            self.skipTest(f"CV evaluation dependencies unavailable: {exc}")
        result = score_vn_blind_ratings(pool_path, rater_a, rater_b, root / "scores.json")
        self.assertEqual(result["status"], "DONE")
        self.assertEqual(len(result["systems"]), 3)
        self.assertIn("cohens_kappa_exact", result["inter_annotator_agreement"])
        self.assertTrue(all("ndcg_at_10" in values for values in result["systems"].values()))

    def test_http_client_sends_form_and_event_contract(self) -> None:
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"status": "accepted"})

        client = HttpBackendClient()
        client._http.close()
        client._http = httpx.Client(base_url="http://localhost:8000", transport=httpx.MockTransport(respond))
        self.addCleanup(client.close)
        client.visual_search(image_bytes=b"JPEG", text_query="black top", box_id=1, top_k=12)
        self.assertEqual(requests[-1].url.path, "/api/v1/visual-search")
        body = requests[-1].content
        self.assertIn(b'name="box_id"', body)
        self.assertIn(b"black top", body)
        client.record_event("demo_test_01", "0000000001", "view", dwell_time_ms=1200)
        self.assertEqual(requests[-1].url.path, "/api/v1/events")
        payload = json.loads(requests[-1].content)
        self.assertEqual(len(payload), 11)
        self.assertEqual(FashionEvent(**payload).dwell_time_ms, 1200)


if __name__ == "__main__":
    unittest.main()
