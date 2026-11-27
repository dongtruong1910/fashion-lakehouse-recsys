"""Offline unit tests for WP-2 Batch 2C (TASK-CV-05B: Multi-Task Fashion Attribute & Metric Head + GATE-CV-3)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.contracts.schemas import (
    AttributePrediction,
    PredictedAttributes,
    ScoredProductItem,
    VisualSearchResponse,
)
from src.cv.attribute_metric_head import (
    MultiTaskFashionAttrMetricHead,
    PKGroupBatchSampler,
    SupervisedContrastiveLoss,
    rerank_visual_candidates,
)
from src.cv.train_attr_metric_head import evaluate_gate_cv3, resolve_attr_metric_output_paths
from src.utils.config import get_paths_config


class TestBatch2CAttrMetricHead(unittest.TestCase):
    def test_attr_metric_head_forward_and_alpha_zero_identity(self) -> None:
        torch.manual_seed(42)
        head = MultiTaskFashionAttrMetricHead(
            input_dim=768,
            hidden_dim=512,
            num_product_types=131,
            num_colours=50,
            num_patterns=30,
            num_index_groups=5,
        ).eval()
        x = torch.randn(8, 768, dtype=torch.float32)
        out_zero = head(x, alpha=0.0)
        self.assertEqual(out_zero["logits_product_type"].shape, (8, 131))
        self.assertEqual(out_zero["logits_colour"].shape, (8, 50))
        self.assertEqual(out_zero["logits_pattern"].shape, (8, 30))
        self.assertEqual(out_zero["logits_index_group"].shape, (8, 5))
        self.assertEqual(out_zero["refined_emb"].shape, (8, 768))

        for tensor in out_zero.values():
            self.assertTrue(torch.isfinite(tensor).all().item())

        norms = torch.linalg.norm(out_zero["refined_emb"], dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

        x_norm = torch.nn.functional.normalize(x, p=2, dim=-1)
        max_diff = float(torch.max(torch.abs(out_zero["refined_emb"] - x_norm)).item())
        self.assertLess(max_diff, 1e-6)

    def test_supcon_loss_handles_no_positives_and_gradients(self) -> None:
        loss_fn = SupervisedContrastiveLoss(temperature=0.07)
        feats_no_pos = torch.randn(6, 64, requires_grad=True)
        unique_labels = torch.arange(6, dtype=torch.long)
        loss_zero = loss_fn(feats_no_pos, unique_labels)
        self.assertTrue(torch.isfinite(loss_zero).item())
        self.assertAlmostEqual(float(loss_zero.item()), 0.0, places=6)

        feats_pos = torch.randn(6, 64, requires_grad=True)
        pos_labels = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
        loss_val = loss_fn(feats_pos, pos_labels)
        self.assertTrue(torch.isfinite(loss_val).item())
        self.assertGreater(float(loss_val.item()), 0.0)
        loss_val.backward()
        self.assertIsNotNone(feats_pos.grad)
        self.assertTrue(torch.isfinite(feats_pos.grad).all().item())

    def test_pk_group_batch_sampler_guarantees_positives(self) -> None:
        # 12 groups with >=2 samples + 3 rare singletons
        labels = [g for g in range(12) for _ in range(4)] + [100, 101, 102]
        sampler = PKGroupBatchSampler(labels, pk_groups_per_batch=4, pk_samples_per_group=3, seed=42)
        batches = list(sampler)
        self.assertGreaterEqual(len(batches), 1)
        for batch in batches:
            batch_labels = [labels[idx] for idx in batch]
            # Every batch must have at least one repeated group label (positive pair)
            self.assertLess(len(set(batch_labels)), len(batch_labels))

    def test_stage35_hierarchical_reranker_ordering_and_missing_attr(self) -> None:
        q_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        c_vecs = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],  # cand 0: wrong type, right colour
                [0.98, 0.1, 0.0, 0.0],  # cand 1: right type + right colour -> should rank 1st
                [0.99, 0.0, 0.1, 0.0],  # cand 2: missing attributes (-1)
            ],
            dtype=np.float32,
        )
        q_probs = {
            "product_type": np.array([0.9, 0.1], dtype=np.float32),
            "colour": np.array([0.85, 0.15], dtype=np.float32),
            "pattern": np.array([0.8, 0.2], dtype=np.float32),
            "index_group": np.array([0.95, 0.05], dtype=np.float32),
        }
        cand_indices = {
            "product_type": np.array([1, 0, -1], dtype=np.int64),
            "colour": np.array([0, 0, -1], dtype=np.int64),
            "pattern": np.array([0, 0, -1], dtype=np.int64),
            "index_group": np.array([0, 0, -1], dtype=np.int64),
        }
        weights = {
            "vis": 1.0,
            "metric": 0.0,
            "product_type": 0.3,
            "colour": 0.2,
            "pattern": 0.05,
            "index_group": 0.02,
        }
        res = rerank_visual_candidates(q_vec, q_vec, q_probs, c_vecs, c_vecs, cand_indices, weights)
        self.assertEqual(int(res["order"][0]), 1)
        self.assertAlmostEqual(float(res["attr_scores"][2]), 0.0, places=6)

    def test_gate_cv3_decision_and_smoke_isolation(self) -> None:
        g_pass = evaluate_gate_cv3(delta_val_i2i_tc_pp=5.0, delta_fp_cat_consistency_pp=-0.3)
        self.assertTrue(g_pass["passed"])
        self.assertEqual(g_pass["decision"], "PASS")

        g_ood = evaluate_gate_cv3(delta_val_i2i_tc_pp=5.0, delta_fp_cat_consistency_pp=-1.5)
        self.assertFalse(g_ood["passed"])
        self.assertEqual(g_ood["decision"], "FAIL_OOD")

        g_in = evaluate_gate_cv3(delta_val_i2i_tc_pp=1.5, delta_fp_cat_consistency_pp=0.0)
        self.assertFalse(g_in["passed"])
        self.assertEqual(g_in["decision"], "FAIL_INDOMAIN")

        paths = get_paths_config()
        smoke_paths = resolve_attr_metric_output_paths(paths, smoke_test=True)
        prod_paths = resolve_attr_metric_output_paths(paths, smoke_test=False)
        self.assertIn("lakehouse_smoke", str(smoke_paths["report"]))
        with self.assertRaises(ValueError):
            resolve_attr_metric_output_paths(
                paths, smoke_test=True, output_override=str(prod_paths["report"])
            )

    def test_schemas_predicted_attributes_backwards_compat(self) -> None:
        # Old instantiation without new optional fields must remain 100% compatible
        legacy_item = ScoredProductItem(
            article_id="0108775015",
            prod_name="Strap top",
            product_type_name="Vest top",
            colour_group_name="Black",
            detector_class="top",
            price=0.0169,
            image_rel_path="010/0108775015.jpg",
            final_score=0.95,
        )
        self.assertIsNone(legacy_item.metric_similarity)
        legacy_resp = VisualSearchResponse(results=[legacy_item], latency_ms=12.3)
        self.assertIsNone(legacy_resp.predicted_attributes)

        # New instantiation with PredictedAttributes + metric_similarity
        attrs = PredictedAttributes(
            product_type=AttributePrediction(label="Vest top", confidence=0.88),
            colour=AttributePrediction(label="Black", confidence=0.95),
            pattern=AttributePrediction(label="Solid", confidence=0.91),
            index_group=AttributePrediction(label="Ladieswear", confidence=0.97),
        )
        new_item = ScoredProductItem(
            article_id="0108775015",
            prod_name="Strap top",
            product_type_name="Vest top",
            colour_group_name="Black",
            detector_class="top",
            price=0.0169,
            image_rel_path="010/0108775015.jpg",
            final_score=0.99,
            metric_similarity=0.94,
        )
        new_resp = VisualSearchResponse(
            results=[new_item], latency_ms=13.1, predicted_attributes=attrs
        )
        dumped = new_resp.model_dump()
        self.assertEqual(dumped["predicted_attributes"]["product_type"]["label"], "Vest top")
        self.assertAlmostEqual(dumped["results"][0]["metric_similarity"], 0.94, places=6)


if __name__ == "__main__":
    unittest.main()
