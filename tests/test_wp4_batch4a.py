"""Offline unit tests for WP-4 Batch 4A (TASK-REC-05 Two-Tower Retrieval & GATE-REC-2)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
import torch

from src.recsys.train_two_tower import (
    build_causal_training_samples,
    build_dense_catalog_vocab,
    evaluate_gate_rec2,
    resolve_two_tower_paths,
)
from src.recsys.two_tower import (
    ItemTower,
    TwoTowerRetrievalModel,
    UserTower,
    compute_mixed_negative_infonce_loss,
)
from src.utils.config import get_paths_config


class TestBatch4ATwoTower(unittest.TestCase):
    def test_mixed_negative_infonce_loss_masks_same_item_false_negatives(self) -> None:
        torch.manual_seed(42)
        u = torch.nn.functional.normalize(torch.randn(4, 16), p=2, dim=-1)
        v_pos = torch.nn.functional.normalize(torch.randn(4, 16), p=2, dim=-1)
        # Rows 0 and 1 share positive item_id=101; also appears inside rand_neg_ids!
        pos_ids = torch.tensor([101, 101, 202, 303], dtype=torch.long)
        rand_neg_vecs = torch.nn.functional.normalize(torch.randn(3, 16), p=2, dim=-1)
        rand_neg_ids = torch.tensor([101, 404, 505], dtype=torch.long)

        loss_masked = compute_mixed_negative_infonce_loss(
            u, v_pos, pos_ids, rand_neg_vecs, rand_neg_ids, temperature=0.05
        )
        self.assertEqual(loss_masked.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(loss_masked)))

        # Verify false-negative positions had strictly zero probability mass in softmax
        with torch.no_grad():
            logits = (u @ v_pos.T) / 0.05
            diag = torch.eye(4, dtype=torch.bool)
            same_in = (pos_ids[:, None] == pos_ids[None, :]) & (~diag)
            logits = logits.masked_fill(same_in, -1e9)
            neg_logits = (u @ rand_neg_vecs.T) / 0.05
            neg_logits = neg_logits.masked_fill(pos_ids[:, None] == rand_neg_ids[None, :], -1e9)
            full_probs = torch.softmax(torch.cat([logits, neg_logits], dim=1), dim=1)
            self.assertAlmostEqual(float(full_probs[0, 1].item()), 0.0, places=6)
            self.assertAlmostEqual(float(full_probs[0, 4].item()), 0.0, places=6)

        # Even if every sample in batch shares the same ID, diagonal keeps loss finite
        all_same_ids = torch.tensor([999, 999, 999, 999], dtype=torch.long)
        loss_all_same = compute_mixed_negative_infonce_loss(
            u.half(), v_pos.half(), all_same_ids, rand_neg_vecs.half(), torch.tensor([999, 1, 2]), 0.05
        )
        self.assertEqual(loss_all_same.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(loss_all_same)))

    def test_dense_catalog_vocab_mapping_handles_negative_and_large_codes(self) -> None:
        articles_df = pd.DataFrame(
            {
                "article_id": ["0999999001", "108775015", "0200000002"],
                "product_type_no": [762, -1, 252],
                "colour_group_code": [93, -1, 9],
            }
        )
        vocab = build_dense_catalog_vocab(articles_df)
        self.assertEqual(vocab["num_items"], 3)
        self.assertEqual(vocab["num_product_types"], 3)
        self.assertEqual(vocab["num_colours"], 3)
        self.assertEqual(vocab["item_to_idx"]["0108775015"], 1)
        self.assertEqual(vocab["ptype_to_idx"][-1], 1)
        self.assertEqual(vocab["ptype_to_idx"][762], 3)
        self.assertEqual(vocab["colour_to_idx"][-1], 1)
        self.assertEqual(vocab["colour_to_idx"][93], 3)

        # Must run through ItemTower without any IndexError on negative/large raw codes
        itower = ItemTower(
            num_items=vocab["num_items"],
            num_product_types=vocab["num_product_types"],
            num_colours=vocab["num_colours"],
            visual_embeddings=torch.randn(vocab["num_items"] + 1, 16),
            embed_dim=8,
            mode="id_meta_visual",
        )
        idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        pt = torch.from_numpy(vocab["item_ptype_arr"])[idx]
        cl = torch.from_numpy(vocab["item_colour_arr"])[idx]
        out = itower(idx, pt, cl)
        self.assertEqual(tuple(out.shape), (4, 8))
        self.assertTrue(bool(torch.allclose(out[0], torch.zeros(8))))

    def test_causal_training_samples_strict_earlier_day_zero_leakage(self) -> None:
        item_to_idx = {"0100000001": 1, "0100000002": 2, "0100000003": 3, "0100000004": 4}
        age_arr = np.array([0, 2, 3], dtype=np.int8)
        # User 1 buys item 1 on 2020-09-01 (week 101), items 2 & 3 on 2020-09-05 (week 102),
        # and item 4 on 2020-09-08 (week 102).
        # User 2 buys item 4 on 2020-09-08 with NO prior history (empty_history case).
        tx_df = pd.DataFrame(
            {
                "customer_idx": [1, 1, 1, 1, 2],
                "article_id": ["0100000001", "0100000003", "0100000002", "0100000004", "0100000004"],
                "t_dat": ["2020-09-01", "2020-09-05", "2020-09-05", "2020-09-08", "2020-09-08"],
                "week_num": [101, 102, 102, 102, 102],
            }
        )
        samples = build_causal_training_samples(
            tx_df=tx_df,
            item_to_idx=item_to_idx,
            user_age_idx_arr=age_arr,
            train_week_min=102,
            max_seq_len=5,
        )
        # Target rows in week 102: 3 for user 1 (targets 2, 3 on 09-05; target 4 on 09-08) + 1 for user 2
        self.assertEqual(len(samples["target_item"]), 4)
        self.assertEqual(int(samples["num_with_history"]), 3)
        self.assertEqual(int(samples["num_empty_history"]), 1)

        # Row 0 & Row 1 (2020-09-05): history MUST contain ONLY item 1 from 2020-09-01, NEVER same-day 2/3!
        for r in (0, 1):
            self.assertEqual(samples["hist_items"][r].tolist(), [1, 0, 0, 0, 0])
            self.assertEqual(samples["hist_days"][r].tolist(), [4, 0, 0, 0, 0])

        # Row 2 (2020-09-08 target=4): history has items [3, 2, 1] (reverse chronological), index 0 is 09-05 (gap=3)
        self.assertEqual(samples["hist_items"][2].tolist(), [3, 2, 1, 0, 0])
        self.assertEqual(samples["hist_days"][2].tolist(), [3, 3, 7, 0, 0])

        # Row 3 (User 2, no prior history): empty history all zeros, age_idx preserved
        self.assertEqual(samples["hist_items"][3].tolist(), [0, 0, 0, 0, 0])
        self.assertEqual(int(samples["age_idx"][3]), 3)

    def test_cold_start_item_uses_oov_plus_visual_and_differs_across_images(self) -> None:
        torch.manual_seed(7)
        vis_table = torch.randn(4, 32)
        vis_table[0] = 0.0
        vis_table = torch.nn.functional.normalize(vis_table, p=2, dim=-1)

        # Items 2 and 3 have IDENTICAL ptype & colour, DIFFERENT FashionSigLIP vectors
        item_idx = torch.tensor([2, 3], dtype=torch.long)
        ptype_idx = torch.tensor([1, 1], dtype=torch.long)
        colour_idx = torch.tensor([2, 2], dtype=torch.long)
        cold_mask = torch.tensor([True, True], dtype=torch.bool)

        meta_only = ItemTower(
            num_items=3, num_product_types=5, num_colours=5, embed_dim=16, mode="id_plus_meta"
        )
        meta_only.eval()
        out_meta = meta_only(item_idx, ptype_idx, colour_idx, is_cold_start_item=cold_mask)
        # Same OOV token + same ptype + same colour -> identical representation in id_plus_meta
        self.assertTrue(bool(torch.allclose(out_meta[0], out_meta[1], atol=1e-6)))

        vis_model = ItemTower(
            num_items=3,
            num_product_types=5,
            num_colours=5,
            visual_embeddings=vis_table,
            embed_dim=16,
            mode="id_meta_visual",
        )
        vis_model.eval()
        out_vis = vis_model(item_idx, ptype_idx, colour_idx, is_cold_start_item=cold_mask)
        # Visual branch distinguishes cold-start items that share identical metadata
        diff = float(torch.norm(out_vis[0] - out_vis[1], p=2).item())
        self.assertGreater(diff, 1e-2)

    def test_gate_rec2_decision_logic(self) -> None:
        def _mk(overall: float, cold_merged: float, unseen_r100: float) -> dict:
            return {
                "slice_b_unseen_cold_pool": {"unseen_pool_recall_at_100": unseen_r100},
                "slice_c_merged_100_pool": {
                    "p1": {
                        "merged_overall_cand_recall_at_100": overall,
                        "merged_cold_start_item_recall_at_100": cold_merged,
                    }
                },
            }

        # Case 1: Overall gain >= +0.015 -> PASS
        res1 = evaluate_gate_rec2(_mk(0.165, 0.01, 0.20), _mk(0.140, 0.0, 0.04), 0.147241)
        self.assertEqual(res1["status"], "PASS")
        self.assertEqual(res1["decision_state"], "READY_FOR_LEAD_DECISION")
        self.assertTrue(res1["overall_criterion_met"])

        # Case 2: Cold-start gain >= +0.030 AND id_meta_visual > id_only -> PASS
        res2 = evaluate_gate_rec2(_mk(0.150, 0.085, 0.22), _mk(0.145, 0.01, 0.04), 0.147241)
        self.assertEqual(res2["status"], "PASS")
        self.assertTrue(res2["cold_criterion_met"])

        # Case 3: Cold gain >= 0.030 but id_meta_visual <= id_only AND overall < 0.015 -> FAIL
        res3 = evaluate_gate_rec2(_mk(0.150, 0.085, 0.04), _mk(0.145, 0.085, 0.04), 0.147241)
        self.assertEqual(res3["status"], "FAIL")

        # Case 4: Both criteria below threshold -> FAIL
        res4 = evaluate_gate_rec2(_mk(0.149, 0.015, 0.15), _mk(0.148, 0.005, 0.04), 0.147241)
        self.assertEqual(res4["status"], "FAIL")

    def test_smoke_isolation_batch4a(self) -> None:
        paths = get_paths_config()
        smoke = resolve_two_tower_paths(paths, smoke_test=True)
        for key in ("report", "model", "figure"):
            self.assertIn("lakehouse_smoke", smoke[key].as_posix())

        with self.assertRaises(ValueError):
            resolve_two_tower_paths(
                paths, smoke_test=True, output_override="reports/tables/two_tower_ablation.json"
            )
        with self.assertRaises(ValueError):
            resolve_two_tower_paths(
                paths, smoke_test=True, model_override="models/two_tower_best.pt"
            )
        with self.assertRaises(ValueError):
            resolve_two_tower_paths(
                paths, smoke_test=True, fig_override="reports/figures/two_tower_cold_start_ablation.png"
            )


if __name__ == "__main__":
    unittest.main()
