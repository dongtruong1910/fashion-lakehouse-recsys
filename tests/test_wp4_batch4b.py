"""Offline unit tests for WP-4 Batch 4B (`TASK-REC-06`): ONNX branchless export, Qdrant update, Out-of-time stacking & beta tuning."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.cv.qdrant_indexer import QdrantCatalogStore
from src.recsys.integrate_two_tower_l4 import (
    compute_z_score_safe,
    merge_wp3_and_twotower_candidates,
    rerank_visual_with_beta,
    resolve_l4_integration_paths,
    select_two_tower_checkpoint_for_week,
)
from src.recsys.two_tower import UserTower, export_user_tower_to_onnx, verify_user_tower_onnx
from src.utils.config import get_paths_config


class TestWP4Batch4B(unittest.TestCase):
    def test_user_tower_onnx_export_parity_normal_and_empty_history(self) -> None:
        torch.manual_seed(42)
        tower = UserTower(embed_dim=16, num_age_buckets=4, num_heads=2, max_seq_len=6, decay_lambda=0.03)
        tmp_dir = repo_root / "data" / "lakehouse_smoke" / "test_artifacts_b4b"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = tmp_dir / "user_tower_unit.onnx"
        export_user_tower_to_onnx(tower, onnx_path, max_seq_len=6, embed_dim=16, opset_version=17)
        res = verify_user_tower_onnx(tower, onnx_path, max_seq_len=6, embed_dim=16, num_runs=5, seed=42)
        self.assertLessEqual(res["ir_version"], 11)
        self.assertEqual(res["normal_nan_count"], 0)
        self.assertEqual(res["empty_history_nan_count"], 0)
        self.assertLess(res["normal_max_abs_diff"], 1e-4)
        self.assertLess(res["empty_history_max_abs_diff"], 1e-4)
        self.assertLess(res["empty_history_norm_max_err"], 1e-4)
        self.assertTrue(res["parity_passed"])

    def test_qdrant_update_two_tower_vectors_uses_update_vectors_not_recreate(self) -> None:
        store = QdrantCatalogStore(collection_name="hm_products_unit")
        mock_client = MagicMock()
        mock_point = MagicMock()
        mock_point.id = 108775015
        mock_point.score = 0.875
        mock_point.payload = {
            "article_id": "0108775015",
            "prod_name": "Strap top",
            "product_type_name": "Vest top",
            "colour_group_name": "Black",
            "detector_class": "top",
            "price": 0.0169,
            "image_rel_path": "010/0108775015.jpg",
        }
        mock_client.query_points.return_value = MagicMock(points=[mock_point])
        store._client = mock_client

        vecs = np.ones((2, 64), dtype=np.float32) * 0.125
        updated = store.update_two_tower_vectors(["0108775015", "0118458003"], vecs, batch_size=10)
        self.assertEqual(updated, 2)
        mock_client.delete_collection.assert_not_called()
        mock_client.create_collection.assert_not_called()
        mock_client.update_vectors.assert_called_once()
        call_kwargs = mock_client.update_vectors.call_args.kwargs
        self.assertEqual(call_kwargs["collection_name"], "hm_products_unit")
        pts = call_kwargs["points"]
        self.assertEqual(pts[0].id, 108775015)
        self.assertIn("two_tower_emb", pts[0].vector)

        hits = store.search_two_tower([0.1] * 64, top_k=5, detector_class="top")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].article_id, "0108775015")
        self.assertEqual(hits[0].candidate_sources, ["qdrant_two_tower"])
        self.assertEqual(mock_client.query_points.call_args.kwargs["using"], "two_tower_emb")

    def test_visual_search_beta_rerank_math_and_zero_std_safety(self) -> None:
        aids = ["0100000001", "0100000002", "0100000003"]
        vis_sims = [0.90, 0.85, 0.80]
        tt_scores = [0.10, 0.90, 0.20]

        order_b0 = rerank_visual_with_beta(aids, vis_sims, tt_scores, beta=0.0)
        self.assertEqual(order_b0, [0, 1, 2])

        order_b3 = rerank_visual_with_beta(aids, vis_sims, tt_scores, beta=0.30)
        self.assertEqual(order_b3[0], 1)

        # Zero-std safety (flat tt_scores must yield zeros and no NaN)
        z_flat = compute_z_score_safe([0.5, 0.5, 0.5])
        self.assertTrue(np.all(np.isfinite(z_flat)))
        self.assertTrue(np.allclose(z_flat, 0.0))
        order_flat = rerank_visual_with_beta(aids, vis_sims, [0.5, 0.5, 0.5], beta=0.20)
        self.assertEqual(order_flat, [0, 1, 2])

    def test_out_of_time_model_routing_prevents_stacking_leakage(self) -> None:
        pre100 = Path("models/two_tower_pre100.pt")
        best = Path("models/two_tower_best.pt")

        for w in (100, 101, 102):
            self.assertEqual(
                select_two_tower_checkpoint_for_week(w, pre100, best, pre100_max_train_week=99, best_max_train_week=102),
                pre100,
            )
        for w in (103, 104):
            self.assertEqual(
                select_two_tower_checkpoint_for_week(w, pre100, best, pre100_max_train_week=99, best_max_train_week=102),
                best,
            )

        with self.assertRaises(ValueError):
            select_two_tower_checkpoint_for_week(100, pre100, best, pre100_max_train_week=102)
        with self.assertRaises(ValueError):
            select_two_tower_checkpoint_for_week(103, pre100, best, best_max_train_week=103)

    def test_expanded_l4_candidate_merge_preserves_wp3_and_deduplicates(self) -> None:
        wp3_rows = [
            {"article_id": f"0100000{i:03d}", "src_count": 1 + (i % 2)}
            for i in range(100)
        ]
        # Top general overlaps with item 0 and 1, plus 15 brand-new general items
        gen_top = ["0100000000", "0100000001"] + [f"0200000{i:03d}" for i in range(15)]
        # Unseen top overlaps with item 0200000000 (added from gen) plus 15 brand-new unseen items
        unseen_top = ["0200000000"] + [f"0300000{i:03d}" for i in range(15)]
        tt_scores = {"0100000000": 0.91, "0200000000": 0.88, "0300000000": 0.77}

        merged = merge_wp3_and_twotower_candidates(
            wp3_rows=wp3_rows,
            tt_general_top100=gen_top,
            tt_unseen_top20=unseen_top,
            tt_score_lookup=tt_scores,
            gen_quota=10,
            unseen_quota=10,
        )
        self.assertEqual(len(merged), 120)
        aids = [r["article_id"] for r in merged]
        self.assertEqual(len(aids), len(set(aids)))
        base_rows = [r for r in merged if r["is_wp3_base"]]
        self.assertEqual(len(base_rows), 100)
        self.assertEqual(base_rows[0]["src_twotower_rank"], 1)
        self.assertEqual(base_rows[0]["src_count"], 2)  # original 1 + 1 from Two-Tower hit
        self.assertAlmostEqual(base_rows[0]["tt_score"], 0.91, places=5)
        self.assertEqual(base_rows[2]["src_twotower_rank"], 999)
        self.assertEqual(base_rows[2]["src_count"], 1)

    def test_smoke_isolation_batch4b(self) -> None:
        paths = get_paths_config()
        smoke_paths = resolve_l4_integration_paths(paths, smoke_test=True)
        for key in (
            "twotower_item_embeddings",
            "two_tower_user_onnx",
            "two_tower_pre100_pt",
            "candidate_features_l4",
            "lgbm_model_prod",
            "lgbm_l3_backup",
            "lgbm_l4_alt",
            "report",
            "figure",
        ):
            self.assertIn("lakehouse_smoke", smoke_paths[key].as_posix())

        with self.assertRaises(ValueError):
            resolve_l4_integration_paths(
                paths, smoke_test=True, cf_l4_override=paths["lakehouse"]["gold"]["candidate_features"]
            )
        with self.assertRaises(ValueError):
            resolve_l4_integration_paths(
                paths, smoke_test=True, onnx_override=paths["models"]["twotower_user_onnx"]
            )
        with self.assertRaises(ValueError):
            resolve_l4_integration_paths(
                paths, smoke_test=False, cf_l4_override=paths["lakehouse"]["gold"]["candidate_features"]
            )


if __name__ == "__main__":
    unittest.main()
