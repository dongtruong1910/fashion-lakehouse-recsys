"""Offline unit tests for WP-2 Batch 2D (`TASK-CV-06`: 3-Tier CV Evaluation & VN Pooled Blind Eval)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.contracts.schemas import PredictedAttributes
from src.cv.attribute_metric_head import AttrMetricHeadONNXRunner
from src.cv.detector import GarmentDetector, resolve_detector_class_from_model_names
from src.cv.eval_3tier_cv import (
    aggregate_end_to_end_metrics,
    compute_box_iou_xyxy,
    match_predictions_to_gt_boxes,
    resolve_3tier_eval_paths,
)
from src.cv.vn_pooled_eval import score_vn_blind_ratings
from src.utils.config import get_paths_config


class TestWP2Batch2D(unittest.TestCase):
    def test_box_iou_and_greedy_matching_1to1(self) -> None:
        self.assertAlmostEqual(compute_box_iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)), 1.0, places=6)
        self.assertAlmostEqual(compute_box_iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)), 0.0, places=6)
        self.assertAlmostEqual(compute_box_iou_xyxy((0, 0, 0, 10), (0, 0, 10, 10)), 0.0, places=6)
        self.assertAlmostEqual(compute_box_iou_xyxy((0, 0, 10, 10), (5, 0, 15, 10)), 50.0 / 150.0, places=6)

        gt = [
            {"bbox_xyxy": (0, 0, 100, 100), "gt_class": "top"},
            {"bbox_xyxy": (200, 200, 300, 300), "gt_class": "skirt"},
        ]
        # Two predictions overlap GT 0; higher confidence (wrong class) must win 1-to-1, leaving no duplicate match
        preds = [
            {"bbox_xyxy": (2, 2, 98, 98), "pred_class": "dress", "confidence": 0.91},
            {"bbox_xyxy": (0, 0, 100, 100), "pred_class": "top", "confidence": 0.65},
        ]
        matches = match_predictions_to_gt_boxes(gt, preds, iou_threshold=0.50)
        self.assertTrue(matches[0]["matched"])
        self.assertEqual(matches[0]["pred_idx"], 0)
        self.assertFalse(matches[0]["class_match"])
        self.assertFalse(matches[1]["matched"])
        self.assertFalse(matches[1]["class_match"])

    def test_aggregate_end_to_end_metrics_penalizes_missed_boxes(self) -> None:
        gt_classes = ["top", "top", "pants", "belt"]
        matched = [True, False, True, False]
        scores = [0.9, 0.8, 0.7, 0.6]  # missed boxes must count as 0.0 in end-to-end
        cls_ok = [True, False, False, False]

        agg = aggregate_end_to_end_metrics(gt_classes, matched, scores, class_match_flags=cls_ok)
        self.assertEqual(agg["num_gt_boxes"], 4)
        self.assertEqual(agg["num_matched_boxes"], 2)
        self.assertAlmostEqual(agg["gt_box_recall_at_iou50"], 0.5, places=6)
        self.assertAlmostEqual(agg["miss_detection_rate"], 0.5, places=6)
        self.assertAlmostEqual(agg["conditional_cat_consistency_at_10"], 0.8, places=6)
        self.assertAlmostEqual(agg["end_to_end_cat_consistency_at_10"], 0.4, places=6)
        self.assertAlmostEqual(agg["pred_class_accuracy_on_matched"], 0.5, places=6)
        self.assertEqual(len(agg["per_class"]), 12)
        self.assertAlmostEqual(agg["per_class"]["top"]["end_to_end_cat_consistency_at_10"], 0.45, places=6)
        self.assertAlmostEqual(agg["per_class"]["belt"]["miss_detection_rate"], 1.0, places=6)

    def test_attr_metric_head_onnx_runner_matches_sidecar_and_returns_dataclass(self) -> None:
        onnx_p = repo_root / "models" / "fashion_attr_metric_head.onnx"
        meta_p = repo_root / "models" / "fashion_attr_metric_head.meta.json"
        if not onnx_p.exists() or not meta_p.exists():
            self.skipTest("fashion_attr_metric_head.onnx/.meta.json not present on disk.")

        runner = AttrMetricHeadONNXRunner(onnx_path=onnx_p, meta_path=meta_p)
        rng = np.random.default_rng(42)
        vecs = rng.normal(0.0, 1.0, size=(4, 768)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=-1, keepdims=True)

        out = runner.predict_batch(vecs, batch_size=2)
        for prob_key in ("probs_product_type", "probs_colour", "probs_pattern", "probs_index_group"):
            sums = np.sum(out[prob_key], axis=1)
            np.testing.assert_allclose(sums, np.ones(4, dtype=np.float32), atol=1e-5)

        ref_norms = np.linalg.norm(out["refined_emb"], axis=1)
        np.testing.assert_allclose(ref_norms, np.ones(4, dtype=np.float32), atol=1e-5)

        single = {k: out[k][0] for k in ("probs_product_type", "probs_colour", "probs_pattern", "probs_index_group")}
        attrs = runner.predict_top1_attributes(single)
        self.assertIsInstance(attrs, PredictedAttributes)
        self.assertIn(attrs.product_type.label, runner.vocabs["product_type"])
        self.assertIn(attrs.colour.label, runner.vocabs["colour"])
        self.assertIn(attrs.pattern.label, runner.vocabs["pattern"])
        self.assertIn(attrs.index_group.label, runner.vocabs["index_group"])
        runner.unload()

    def test_detector_onnx_loader_sets_task_detect_and_guard(self) -> None:
        mock_model = MagicMock()
        with patch("ultralytics.YOLO", return_value=mock_model) as mock_yolo_cls:
            det = GarmentDetector(weights_path="models/yolo11m_fashion_fp16.onnx", device="cuda")
            det.load()
            mock_yolo_cls.assert_called_once_with("models/yolo11m_fashion_fp16.onnx", task="detect")
            self.assertTrue(det._is_onnx)

        # Ontology guard A04 must reject generic COCO80 names
        with self.assertRaises(RuntimeError):
            resolve_detector_class_from_model_names(
                cls_id=0,
                model_names={0: "person", 1: "bicycle"},
                fashion12_map={0: "top", 1: "outerwear"},
            )

    def test_vn_pooled_blind_scoring_shared_idcg_and_kappa(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pool_p = tmp_dir / "blind_pool.json"
            ra_p = tmp_dir / "rater_a.csv"
            rb_p = tmp_dir / "rater_b.csv"
            out_p = tmp_dir / "vn_eval.json"

            cands = ["0100000001", "0100000002", "0100000003", "0100000004"]
            pool_data = {
                "seed": 42,
                "systems": ["sys_good", "sys_poor"],
                "queries": [
                    {
                        "query_id": "vn_000_test",
                        "system_rankings": {
                            "sys_good": ["0100000001", "0100000002", "0100000003"],
                            "sys_poor": ["0100000004", "0100000003", "0100000002"],
                        },
                        "blind_candidates": [{"article_id": aid} for aid in reversed(cands)],
                    }
                ],
            }
            pool_p.write_text(json.dumps(pool_data), encoding="utf-8")

            # Deduplicated pool items rated 3, 2, 1, 0 with mild disagreement for valid non-zero variance Kappa
            ratings_a = {"0100000001": 3, "0100000002": 2, "0100000003": 1, "0100000004": 0}
            ratings_b = {"0100000001": 3, "0100000002": 2, "0100000003": 0, "0100000004": 0}
            for path_csv, r_map in ((ra_p, ratings_a), (rb_p, ratings_b)):
                with path_csv.open("w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=["query_id", "article_id", "relevance_0_to_3"])
                    w.writeheader()
                    for aid, sc in r_map.items():
                        w.writerow({"query_id": "vn_000_test", "article_id": aid, "relevance_0_to_3": sc})

            res = score_vn_blind_ratings(pool_p, ra_p, rb_p, out_p, update_3tier_report=False)
            self.assertEqual(res["inter_annotator_agreement"]["status"], "ok")
            self.assertGreater(res["inter_annotator_agreement"]["kappa"] if "kappa" in res["inter_annotator_agreement"] else res["inter_annotator_agreement"]["cohens_kappa_exact"], 0.5)
            self.assertAlmostEqual(res["systems"]["sys_good"]["ndcg_at_10"], 1.0, places=6)
            self.assertLess(res["systems"]["sys_poor"]["ndcg_at_10"], 0.5)

    def test_smoke_isolation_batch2d(self) -> None:
        paths = get_paths_config()
        smoke_p = resolve_3tier_eval_paths(paths, smoke_test=True)
        prod_p = resolve_3tier_eval_paths(paths, smoke_test=False)
        for k in ("report", "fig_summary", "fig_qualitative"):
            self.assertIn("lakehouse_smoke", smoke_p[k].as_posix())

        with self.assertRaises(ValueError):
            resolve_3tier_eval_paths(paths, smoke_test=True, output_override=str(prod_p["report"]))
        with self.assertRaises(ValueError):
            resolve_3tier_eval_paths(paths, smoke_test=True, fig_override=str(prod_p["fig_summary"]))
        with self.assertRaises(ValueError):
            resolve_3tier_eval_paths(paths, smoke_test=True, qual_fig_override=str(prod_p["fig_qualitative"]))


if __name__ == "__main__":
    unittest.main()
