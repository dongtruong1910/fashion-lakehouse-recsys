"""Unit tests for WP-1 Batch 1B (TASK-01 Docker+PostgreSQL 16 ACID & TASK-CV-02 Zero-Shot Pipeline)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

from scripts.pack_hm_images_tar import collect_images_to_pack
from src.contracts.schemas import FashionEvent
from src.cv.benchmark_zeroshot import (
    compute_zeroshot_retrieval_metrics,
    resolve_benchmark_output_path,
)
from src.cv.embedder import MultimodalEmbedder, get_text_tokenizer_kwargs
from src.utils.config import get_model_config, get_paths_config

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestBatch1BInfraAndCV(unittest.TestCase):
    def test_docker_compose_and_postgres_sql_contract(self) -> None:
        compose_path = REPO_ROOT / "docker-compose.yml"
        compose_data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        services = compose_data["services"]

        self.assertIn("postgres", services)
        pg = services["postgres"]
        self.assertEqual(pg["image"], "postgres:16-alpine")
        self.assertEqual(pg["mem_limit"], "512m")
        self.assertIn("5432:5432", pg["ports"])

        self.assertIn("kafka", services)
        kafka_env = services["kafka"]["environment"]
        self.assertEqual(kafka_env["KAFKA_LOG_DIRS"], "/var/lib/kafka/data")

        sql_text = (REPO_ROOT / "sql" / "init_postgres.sql").read_text(encoding="utf-8")
        for tbl in ("app_users", "app_cart_items", "app_orders", "app_order_items"):
            self.assertIn(f"CREATE TABLE IF NOT EXISTS {tbl}", sql_text)

        env_text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        for var in ("POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD"):
            self.assertIn(var, env_text)

    def test_fashion_event_dwell_time_ms_validation(self) -> None:
        base_kwargs = {
            "event_id": "550e8400-e29b-41d4-a716-446655440000",
            "event_time": "2026-11-26T12:00:00Z",
            "ingest_time": "2026-11-26T12:00:00Z",
            "customer_id": "demo_user_1",
            "article_id": "0108775015",
            "event_type": "click",
            "source": "ui",
            "price": 0.0169,
            "sales_channel_id": 2,
            "original_t_dat": None,
        }

        for valid_dwell in (None, 0, 14500):
            ev = FashionEvent(**base_kwargs, dwell_time_ms=valid_dwell)
            self.assertEqual(ev.dwell_time_ms, valid_dwell)

        for invalid_dwell in (-1, True, "100"):
            with self.assertRaises(ValueError):
                FashionEvent(**base_kwargs, dwell_time_ms=invalid_dwell)  # type: ignore[arg-type]

    def test_zeroshot_retrieval_metrics_and_self_exclusion(self) -> None:
        # 4 synthetic items in 4D:
        # Items 0 & 1 share (Vest top, Black, top) and point along +e0 (very close)
        # Item 2 is (Trousers, Blue, pants) along +e2
        # Item 3 is (Trousers, Blue, pants) along +e3 (different vector from item 2, so item 2's top-1 I2I neighbor is item 0/1 or item 3 depending on sim)
        # Let's construct exact similarities:
        # Item 0 & 1 both ~ [1, 0, 0, 0] -> I2I neighbor of 0 (excluding 0 itself!) is 1 (same type+colour & detector_class)
        # Item 2 & 3 both ~ [0, 0, 1, 0] -> I2I neighbor of 2 (excluding 2 itself!) is 3 (same type+colour & detector_class)
        image_embs = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.99, 0.14, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.99, 0.14],
            ],
            dtype=np.float32,
        )
        # Text queries:
        # q0 matches item 0 best; q1 matches item 1 best; q2 matches item 2 best; q3 matches item 3 best
        text_embs = np.array(
            [
                [1.0, -0.05, 0.0, 0.0],
                [0.92, 0.39, 0.0, 0.0],
                [0.0, 0.0, 1.0, -0.05],
                [0.0, 0.0, 0.92, 0.39],
            ],
            dtype=np.float32,
        )
        meta = pd.DataFrame(
            {
                "article_id": ["0100001001", "0100001002", "0200001001", "0200002001"],
                "product_code": ["0100001", "0100001", "0200001", "0200002"],
                "product_type_name": ["Vest top", "Vest top", "Trousers", "Trousers"],
                "colour_group_name": ["Black", "Black", "Blue", "Blue"],
                "detector_class": ["top", "top", "pants", "pants"],
            }
        )

        m = compute_zeroshot_retrieval_metrics(image_embs, text_embs, meta, query_chunk_size=2)
        self.assertEqual(m["num_queries"], 4)
        self.assertEqual(m["t2i_recall_at_1"], 1.0)
        self.assertEqual(m["t2i_recall_at_5"], 1.0)
        self.assertEqual(m["t2i_recall_at_10"], 1.0)
        self.assertEqual(m["t2i_product_code_recall_at_10"], 1.0)
        # Excluding self, k_i2i=3: out of 3 other items, exactly 1 shares (type, colour) and detector_class -> 1/3
        self.assertAlmostEqual(m["i2i_precision_at_10_type_colour"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(m["i2i_precision_at_10_detector_class"], 1.0 / 3.0, places=5)

        paths = get_paths_config()
        smoke_out = resolve_benchmark_output_path(paths, smoke_test=True)
        prod_out = resolve_benchmark_output_path(paths, smoke_test=False)
        self.assertIn("lakehouse_smoke", str(smoke_out))
        self.assertNotEqual(smoke_out.resolve(), prod_out.resolve())
        with self.assertRaises(ValueError):
            resolve_benchmark_output_path(paths, smoke_test=True, output_override=str(prod_out))

    def test_embedder_config_providers_and_tokenizer_kwargs(self) -> None:
        cv_cfg = get_model_config()["cv"]
        candidates = cv_cfg["zeroshot_candidates"]
        self.assertEqual(
            set(candidates.keys()),
            {"clip_b32", "siglip2_base", "fashion_siglip", "fashion_clip"},
        )
        self.assertEqual(candidates["clip_b32"]["provider"], "transformers")
        self.assertEqual(candidates["siglip2_base"]["provider"], "transformers")
        self.assertEqual(candidates["fashion_clip"]["provider"], "transformers")
        self.assertEqual(candidates["fashion_siglip"]["provider"], "open_clip")
        self.assertEqual(candidates["fashion_siglip"]["open_clip_id"], "hf-hub:Marqo/marqo-fashionSigLIP")

        siglip_kw = get_text_tokenizer_kwargs(
            candidates["siglip2_base"]["model_id"], candidates["siglip2_base"]
        )
        self.assertEqual(siglip_kw["padding"], "max_length")
        self.assertEqual(siglip_kw["max_length"], 64)

        clip_kw = get_text_tokenizer_kwargs(
            candidates["clip_b32"]["model_id"], candidates["clip_b32"]
        )
        self.assertEqual(clip_kw["padding"], True)
        self.assertEqual(clip_kw["max_length"], 77)

        emb = MultimodalEmbedder(candidate_key="fashion_siglip", device="cpu")
        self.assertEqual(emb.provider, "open_clip")
        self.assertEqual(emb.open_clip_id, "hf-hub:Marqo/marqo-fashionSigLIP")
        self.assertEqual(emb.embed_dim, 768)

    def test_colab_notebook_and_tar_packer(self) -> None:
        nb_path = REPO_ROOT / "colab" / "run_cv_zeroshot_and_extract.ipynb"
        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb_data["nbformat"], 4)
        all_source = "\n".join("".join(c.get("source", [])) for c in nb_data["cells"])
        self.assertIn("runtime.unassign()", all_source)
        self.assertIn("benchmark_zeroshot.py", all_source)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_dir = tmp / "images"
            (img_dir / "010").mkdir(parents=True)
            (img_dir / "010" / "0108775015.jpg").write_bytes(b"jpg1")
            (img_dir / "010" / "0108775044.jpg").write_bytes(b"jpg2")

            split_pq = tmp / "split.parquet"
            pd.DataFrame(
                {
                    "article_id": ["0108775015", "0108775044", "0108775099"],
                    "image_rel_path": ["010/0108775015.jpg", "010/0108775044.jpg", "010/0108775099.jpg"],
                    "has_image": [True, True, False],
                    "split": ["train", "val", "test"],
                }
            ).to_parquet(split_pq, index=False)

            vt_entries = collect_images_to_pack(split_pq, img_dir, mode="val-test")
            self.assertEqual(len(vt_entries), 1)
            self.assertEqual(vt_entries[0][1], "images/010/0108775044.jpg")

            full_entries = collect_images_to_pack(split_pq, img_dir, mode="full")
            self.assertEqual(len(full_entries), 2)


if __name__ == "__main__":
    unittest.main()
