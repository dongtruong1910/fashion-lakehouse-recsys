"""Offline unit tests for WP-3 Batch 3B (TASK-REC-04: Unified LightGBM LambdaRank, RQ1 & GATE-REC-1)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.recsys.lgbm_ranker import CATEGORICAL_FEATURES, FEATURE_COLUMNS, UnifiedLGBMRanker
from src.recsys.train_lgbm_ranker import (
    evaluate_gate_rec1,
    evaluate_ranked_predictions,
    get_visual_ablation_feature_cols,
    resolve_lgbm_paths,
)
from src.utils.config import get_paths_config


def _make_synthetic_rank_frame(seed: int = 42, include_all_zero: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for w in (101, 102):
        for u in range(1, 11):
            all_zero = include_all_zero and (u in (9, 10))
            for i in range(10):
                label = 1 if (not all_zero and i == 0) else 0
                row: dict[str, object] = {
                    "target_week": w,
                    "customer_idx": u,
                    "article_id": f"{100000 + i:010d}",
                    "label": label,
                }
                for col in FEATURE_COLUMNS:
                    if col in CATEGORICAL_FEATURES:
                        row[col] = int(rng.integers(1, 5))
                    elif "rank" in col:
                        row[col] = 1 if label == 1 else int(rng.integers(2, 50))
                    elif col in ("src_count", "user_item_purchase_cnt", "days_since_last_buy_item", "item_sales_1w", "item_sales_4w", "user_age", "user_total_tx_4w"):
                        row[col] = int(rng.integers(1, 20))
                    else:
                        row[col] = float(0.8 if label == 1 else rng.uniform(0.0, 0.5))
                rows.append(row)
    return pd.DataFrame(rows)


class TestBatch3BLGBMRanker(unittest.TestCase):
    def test_lgbm_ranker_lambdarank_train_save_load_parity(self) -> None:
        train_df = _make_synthetic_rank_frame(seed=42, include_all_zero=True)
        val_df = _make_synthetic_rank_frame(seed=7, include_all_zero=False)

        with tempfile.TemporaryDirectory() as tmp:
            m_path = Path(tmp) / "lgbm.txt"
            ranker = UnifiedLGBMRanker(model_path=m_path)
            ranker.train(
                train_df,
                val_df,
                drop_all_zero_train_groups=True,
                params_override={
                    "objective": "lambdarank",
                    "metric": "ndcg",
                    "n_estimators": 15,
                    "early_stopping_rounds": 5,
                    "min_child_samples": 5,
                },
            )
            self.assertTrue(m_path.exists())
            self.assertGreater(ranker.best_iteration, 0)

            s_mem = ranker.predict_scores(val_df)
            reloaded = UnifiedLGBMRanker(model_path=m_path)
            reloaded.load()
            s_disk = reloaded.predict_scores(val_df)
            self.assertLess(float(np.max(np.abs(s_mem - s_disk))), 1e-6)

            contrib = reloaded.predict_contrib(val_df)
            self.assertEqual(contrib.shape, (len(val_df), len(FEATURE_COLUMNS) + 1))
            np.testing.assert_allclose(contrib.sum(axis=1), s_disk, atol=1e-4)

    def test_lgbm_ranker_binary_objective_and_subsample_freq(self) -> None:
        train_df = _make_synthetic_rank_frame(seed=42, include_all_zero=True)
        val_df = _make_synthetic_rank_frame(seed=9, include_all_zero=False)
        ranker = UnifiedLGBMRanker()
        booster = ranker.train(
            train_df,
            val_df,
            params_override={"objective": "binary", "n_estimators": 10, "early_stopping_rounds": 5, "min_child_samples": 5, "subsample": 0.8},
        )
        self.assertGreaterEqual(int(booster.params.get("subsample_freq", 0)), 1)
        self.assertEqual(booster.params.get("objective"), "binary")
        scores = ranker.predict_scores(val_df)
        self.assertEqual(len(scores), len(val_df))
        self.assertTrue(np.isfinite(scores).all())

    def test_evaluate_ranked_predictions_uses_full_ground_truth(self) -> None:
        # Trap check (m_u = 3 purchases in silver/transactions, only 1 in candidates at rank 1 -> AP@12 must be 1/3)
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
        full_gt = {1: ["0000000001", "0000000998", "0000000999"]}
        res = evaluate_ranked_predictions(eval_df, scores, full_gt, k=12, cand_k=100)
        self.assertAlmostEqual(res["map_at_12"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(res["recall_at_12"], 1.0 / 3.0, places=6)

    def test_visual_ablation_feature_subset_excludes_only_visual(self) -> None:
        sub = get_visual_ablation_feature_cols(FEATURE_COLUMNS)
        self.assertEqual(len(sub), 23)
        self.assertNotIn("visual_affinity_score", sub)
        for cat in CATEGORICAL_FEATURES:
            self.assertIn(cat, sub)

    def test_gate_rec1_decision_logic(self) -> None:
        g_pass = evaluate_gate_rec1(0.0300, 0.0266, 0.0305, 0.0269, min_dev_gain=0.0010)
        self.assertEqual(g_pass["status"], "PASS")
        self.assertEqual(g_pass["decision_state"], "READY_FOR_LEAD_DECISION")

        g_fail_low = evaluate_gate_rec1(0.0260, 0.0266, 0.0265, 0.0269, min_dev_gain=0.0010)
        self.assertEqual(g_fail_low["status"], "FAIL")

        g_fail_small = evaluate_gate_rec1(0.0270, 0.0266, 0.0272, 0.0269, min_dev_gain=0.0010)
        self.assertEqual(g_fail_small["status"], "FAIL")

    def test_smoke_isolation_batch3b(self) -> None:
        paths = get_paths_config()
        smoke_p = resolve_lgbm_paths(paths, smoke_test=True)
        prod_p = resolve_lgbm_paths(paths, smoke_test=False)
        for k in ("report", "model", "shap_fig"):
            self.assertIn("lakehouse_smoke", str(smoke_p[k]))
            self.assertNotEqual(smoke_p[k].resolve(), prod_p[k].resolve())

        with self.assertRaises(ValueError):
            resolve_lgbm_paths(paths, smoke_test=True, output_override=str(prod_p["report"]))
        with self.assertRaises(ValueError):
            resolve_lgbm_paths(paths, smoke_test=True, model_override=str(prod_p["model"]))
        with self.assertRaises(ValueError):
            resolve_lgbm_paths(paths, smoke_test=True, shap_override=str(prod_p["shap_fig"]))


if __name__ == "__main__":
    unittest.main()
