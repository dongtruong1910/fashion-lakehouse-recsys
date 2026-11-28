"""Offline unit tests for Batch Hotfix Pre-WP5 (P0-1, P0-3, P1-1, P1-4, P2-3)."""

from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock

import numpy as np
import pyarrow.parquet as pq
import torch

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from spark_jobs.streaming.s1_stream_processor import get_kafka_event_spark_schema
from src.contracts.schemas import FashionEvent
from src.cv.qdrant_indexer import QdrantCatalogStore
from src.recsys.integrate_two_tower_l4 import select_visual_candidates_excluding_query
from src.recsys.train_lgbm_ranker import evaluate_ranked_predictions
from src.streaming.event_simulator import build_fashion_event


class TestHotfixPreWP5(unittest.TestCase):
    def test_spark_kafka_schema_matches_fashion_event_11_fields(self) -> None:
        spark_schema = get_kafka_event_spark_schema()
        spark_names = [f.name for f in spark_schema.fields]
        contract_names = [f.name for f in fields(FashionEvent)]
        self.assertEqual(len(contract_names), 11)
        self.assertIn("dwell_time_ms", contract_names)
        self.assertEqual(spark_names, contract_names)

        ev_replay = build_fashion_event(
            customer_id="demo_replay",
            article_id="0108775015",
            source="replay",
            dwell_time_ms=5000,
        )
        self.assertIsNone(ev_replay.dwell_time_ms)

        ev_ui = build_fashion_event(
            customer_id="demo_ui",
            article_id="0108775015",
            source="ui",
            dwell_time_ms=5000,
        )
        self.assertEqual(ev_ui.dwell_time_ms, 5000)

    def test_beta_sweep_excludes_query_self_row(self) -> None:
        pool_rows = np.array([10, 20, 30, 40, 50], dtype=np.int64)
        sim_scores = torch.tensor([0.75, 0.92, 1.00, 0.88, 0.81], dtype=torch.float32)
        sel_rows, sel_sims = select_visual_candidates_excluding_query(
            pool_rows=pool_rows,
            sim_scores=sim_scores,
            q_row=30,
            k_top=50,
        )
        self.assertNotIn(30, sel_rows.tolist())
        self.assertEqual(len(sel_rows), 4)
        self.assertEqual(sel_rows.tolist(), [20, 40, 50, 10])
        self.assertTrue(np.all(sel_sims <= 0.93))

    def test_evaluate_ranked_predictions_exact_pool_k_keys(self) -> None:
        import pandas as pd

        eval_df = pd.DataFrame(
            {
                "customer_idx": [1, 1, 1],
                "article_id": ["0000000001", "0000000002", "0000000003"],
                "label": [1, 0, 0],
                "src_repurchase_rank": [1, 999, 999],
                "src_als_rank": [999, 1, 2],
                "visual_affinity_score": [0.9, 0.2, 0.1],
            }
        )
        scores = np.array([0.99, 0.50, 0.10], dtype=np.float32)
        gt = {1: ["0000000001"]}

        res_120 = evaluate_ranked_predictions(eval_df, scores, gt, k=12, cand_k=120)
        self.assertEqual(res_120["candidate_pool_k"], 120)
        self.assertIn("candidate_recall_at_120", res_120)
        self.assertIn("candidate_recall_at_pool", res_120)
        self.assertNotIn("candidate_recall_at_100", res_120)

        res_100 = evaluate_ranked_predictions(eval_df, scores, gt, k=12, cand_k=100)
        self.assertEqual(res_100["candidate_pool_k"], 100)
        self.assertIn("candidate_recall_at_100", res_100)
        self.assertIn("candidate_recall_at_pool", res_100)

    def test_qdrant_search_visual_with_vectors_and_4_attributes(self) -> None:
        store = QdrantCatalogStore(collection_name="hm_products_unit")
        mock_client = MagicMock()
        mock_point = MagicMock()
        mock_point.id = 108775015
        mock_point.score = 0.9123
        mock_point.vector = {"visual_emb": [0.1] * 768}
        mock_point.payload = {
            "article_id": "0108775015",
            "prod_name": "Strap top",
            "product_type_name": "Vest top",
            "colour_group_name": "Black",
            "graphical_appearance_name": "Solid",
            "index_group_name": "Ladieswear",
            "detector_class": "top",
            "price": 0.0169,
            "image_rel_path": "010/0108775015.jpg",
        }
        mock_client.query_points.return_value = MagicMock(points=[mock_point])
        store._client = mock_client

        items, vecs = store.search_visual_with_vectors([0.2] * 768, top_k=10, detector_class="top")
        self.assertEqual(mock_client.query_points.call_args.kwargs["with_vectors"], ["visual_emb"])
        self.assertEqual(len(items), 1)
        self.assertEqual(vecs.shape, (1, 768))
        self.assertEqual(vecs.dtype, np.float32)
        self.assertEqual(items[0].product_type_name, "Vest top")
        self.assertEqual(items[0].colour_group_name, "Black")
        self.assertEqual(items[0].graphical_appearance_name, "Solid")
        self.assertEqual(items[0].index_group_name, "Ladieswear")

    def test_onnx_sidecars_load_and_match_online_contract(self) -> None:
        attr_meta_p = repo_root / "models" / "fashion_attr_metric_head.meta.json"
        tt_meta_p = repo_root / "models" / "two_tower_user.meta.json"
        self.assertTrue(attr_meta_p.exists(), f"Missing {attr_meta_p}")
        self.assertTrue(tt_meta_p.exists(), f"Missing {tt_meta_p}")

        attr_meta = json.loads(attr_meta_p.read_text(encoding="utf-8"))
        for req_k in ("schema_version", "vocabs", "selected_alpha", "selected_rerank_weights", "onnx_io"):
            self.assertIn(req_k, attr_meta)
        for attr_k in ("product_type", "colour", "pattern", "index_group"):
            self.assertIn(attr_k, attr_meta["vocabs"])

        tt_meta = json.loads(tt_meta_p.read_text(encoding="utf-8"))
        for req_k in ("schema_version", "age_bucket_to_idx", "unk_age_idx", "onnx_inputs", "onnx_outputs"):
            self.assertIn(req_k, tt_meta)

        tt_onnx_p = repo_root / "models" / "two_tower_user.onnx"
        if tt_onnx_p.exists():
            import onnxruntime as ort

            sess = ort.InferenceSession(str(tt_onnx_p), providers=["CPUExecutionProvider"])
            graph_inputs = [inp.name for inp in sess.get_inputs()]
            meta_inputs = [spec["name"] for spec in tt_meta["onnx_inputs"]]
            self.assertEqual(graph_inputs, meta_inputs)

    def test_item_features_latest_has_17_columns_no_nulls(self) -> None:
        parquet_p = repo_root / "data" / "lakehouse" / "gold" / "item_features_latest.parquet"
        if not parquet_p.exists():
            self.skipTest(f"{parquet_p} not present on disk")
        tbl = pq.read_table(parquet_p)
        self.assertEqual(tbl.num_rows, 105542)
        self.assertEqual(tbl.num_columns, 17)
        for col_name in ("detail_desc", "graphical_appearance_name", "index_group_name"):
            self.assertIn(col_name, tbl.column_names)
        for col in tbl.columns:
            self.assertEqual(col.null_count, 0)


if __name__ == "__main__":
    unittest.main()
