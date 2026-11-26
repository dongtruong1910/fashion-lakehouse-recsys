"""Unit tests for WP-1 Batch 1A (TASK-BD-02, TASK-REC-01, TASK-CV-01).

Covers:
1. Temporal zero-leakage enforcement on target weeks 103 / 104 and baseline helpers.
2. Time-Decayed Popularity (lambda=0.08) calculation and ranking in Spark.
3. Co-occurrence basket cap & outfit complementary category filtering in Spark.
4. Stratified product_code group split determinism and zero-overlap guarantees.
5. Smoke-test output path isolation across Batch 1A jobs.
"""

from __future__ import annotations

from datetime import date
import math
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from scripts.eval_recsys_baselines import evaluate_predictions_dict, resolve_eval_paths
from spark_jobs.batch.b2_eda_stats import resolve_eda_paths
from spark_jobs.batch.b3_popularity import (
    compute_popularity_frames_for_week,
    resolve_popularity_io_paths,
)
from spark_jobs.batch.b4_cooccurrence import (
    compute_cooccurrence_frames_for_week,
    resolve_cooccurrence_io_paths,
)
from spark_jobs.spark_session import build_spark_session
from src.cv.split_data import assign_stratified_product_code_splits, validate_split_integrity
from src.recsys.baselines import (
    build_baseline_predictions,
    compute_user_cooccurrence_candidates,
    compute_user_repurchase_candidates,
)
from src.utils.config import get_class_mapping_config, get_paths_config
from src.utils.id_utils import validate_no_temporal_leakage


class TestBatch1ANonSpark(unittest.TestCase):
    def test_temporal_leakage_guard_and_baseline_helpers(self) -> None:
        # Week 103 starts 2020-09-09; Week 104 starts 2020-09-16
        validate_no_temporal_leakage("2020-09-08", 103)
        with self.assertRaises(ValueError):
            validate_no_temporal_leakage("2020-09-09", 103)

        validate_no_temporal_leakage("2020-09-15", 104)
        with self.assertRaises(ValueError):
            validate_no_temporal_leakage("2020-09-16", 104)

        leaky_hist = pd.DataFrame(
            {
                "customer_idx": [1, 1],
                "article_id": ["0108775015", "0108775044"],
                "t_dat": [date(2020, 9, 8), date(2020, 9, 9)],
            }
        )
        with self.assertRaises(ValueError):
            compute_user_repurchase_candidates(leaky_hist, target_week=103)
        with self.assertRaises(ValueError):
            compute_user_cooccurrence_candidates(
                leaky_hist,
                cooc_map={"0108775015": [("0108775044", 0.5)]},
                target_week=103,
            )

        # Clean history should rank more recent / higher-weight repurchase first
        clean_hist = pd.DataFrame(
            {
                "customer_idx": [10, 10, 10],
                "article_id": ["0108775015", "0108775044", "0108775044"],
                "t_dat": [date(2020, 9, 8), date(2020, 9, 1), date(2020, 9, 7)],
            }
        )
        rep = compute_user_repurchase_candidates(clean_hist, target_week=103, decay_lambda=0.08)
        # 0108775044: exp(-0.08*7) + exp(-0.08*1) = 0.5712 + 0.9231 = 1.4943 > 0108775015: exp(0) = 1.0
        self.assertEqual(rep[10], ["0108775044", "0108775015"])

        preds = build_baseline_predictions(
            eval_users=[10],
            user_age_buckets={10: "23-30"},
            global_pop=["0999999001", "0999999002"],
            age_pop_map={"23-30": ["0999999002", "0999999001"]},
            repurchase_map=rep,
            cooc_cand_map={10: ["0706016001"]},
            max_candidates=4,
        )
        gt = {10: {"0108775044"}}
        m_l0 = evaluate_predictions_dict(gt, preds["L0_global_pop"])
        m_l1 = evaluate_predictions_dict(gt, preds["L1_hybrid_heuristic"])
        self.assertGreater(m_l1["map_at_12"], m_l0["map_at_12"])
        self.assertEqual(m_l1["map_at_12"], 1.0)

    def test_product_code_split_zero_overlap_and_deterministic(self) -> None:
        # Build synthetic catalog of 200 product_codes with 2-3 color variants each
        rows = []
        classes = ["top", "pants", "dress", "shoe"]
        for p_idx in range(1, 201):
            pcode = f"{p_idx:07d}"
            det_cls = classes[p_idx % len(classes)]
            n_variants = 2 + (p_idx % 2)
            for v in range(1, n_variants + 1):
                aid = f"{pcode}{v:03d}"
                rows.append(
                    {
                        "article_id": aid,
                        "product_code": pcode,
                        "detector_class": det_cls,
                    }
                )
        df = pd.DataFrame(rows)

        split_a = assign_stratified_product_code_splits(df, seed=42)
        split_b = assign_stratified_product_code_splits(df, seed=42)
        validate_split_integrity(split_a, expected_rows=len(df))
        pd.testing.assert_frame_equal(split_a, split_b)

        # Check product_code split proportions (~85% / 7.5% / 7.5%)
        pcode_splits = split_a[["product_code", "split"]].drop_duplicates()["split"].value_counts()
        self.assertEqual(int(pcode_splits["val"]), 15)
        self.assertEqual(int(pcode_splits["test"]), 15)
        self.assertEqual(int(pcode_splits["train"]), 170)

    def test_smoke_path_isolation_batch1a(self) -> None:
        paths = get_paths_config()
        _, eda_smoke_out = resolve_eda_paths(paths, smoke_test=True)
        _, eda_full_out = resolve_eda_paths(paths, smoke_test=False)
        self.assertNotEqual(eda_smoke_out.resolve(), eda_full_out.resolve())
        with self.assertRaises(ValueError):
            resolve_eda_paths(paths, smoke_test=True, output_override=str(eda_full_out))

        pop_smoke = resolve_popularity_io_paths(paths, smoke_test=True)
        self.assertIn("lakehouse_smoke", pop_smoke["gold_popularity_global"])

        cooc_smoke = resolve_cooccurrence_io_paths(paths, smoke_test=True)
        self.assertIn("lakehouse_smoke", cooc_smoke["gold_cooccurrence_all"])

        _, eval_smoke_out = resolve_eval_paths(paths, smoke_test=True)
        _, eval_full_out = resolve_eval_paths(paths, smoke_test=False)
        self.assertNotEqual(eval_smoke_out.resolve(), eval_full_out.resolve())


class TestBatch1ASparkJobs(unittest.TestCase):
    spark = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.spark = build_spark_session("Test_Batch1A_Spark")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.spark is not None:
            cls.spark.stop()
            cls.spark = None

    def test_time_decayed_popularity_formula_and_rank(self) -> None:
        from pyspark.sql import functions as F

        # Target week 103 starts 2020-09-09 -> cutoff_date = 2020-09-08
        tx_rows = [
            # item A: 1 buy on 2020-09-08 (delta=0 -> weight=1.0)
            ("2020-09-08", 102, 0, "0108775015"),
            # item B: 2 buys on 2020-08-29 (delta=10 -> each exp(-0.8) = 0.449329 -> total 0.898658)
            ("2020-08-29", 100, 0, "0108775044"),
            ("2020-08-29", 100, 1, "0108775044"),
            # item C: 1 buy INSIDE week 103 (2020-09-09) -> MUST be excluded!
            ("2020-09-09", 103, 0, "0999999001"),
        ]
        cust_rows = [(0, "23-30"), (1, "31-45")]
        with tempfile.TemporaryDirectory() as tmpdir:
            tx_path = str(Path(tmpdir) / "tx.parquet")
            cust_path = str(Path(tmpdir) / "cust.parquet")
            pd.DataFrame(
                tx_rows, columns=["t_dat", "week_num", "customer_idx", "article_id"]
            ).to_parquet(tx_path, index=False)
            pd.DataFrame(cust_rows, columns=["customer_idx", "age_bucket"]).to_parquet(
                cust_path, index=False
            )

            df_tx = (
                self.spark.read.parquet(tx_path)
                .withColumn("t_dat", F.to_date("t_dat"))
                .withColumn("week_num", F.col("week_num").cast("smallint"))
                .withColumn("customer_idx", F.col("customer_idx").cast("int"))
            )
            df_cust = self.spark.read.parquet(cust_path).withColumn(
                "customer_idx", F.col("customer_idx").cast("int")
            )

            pop_global, pop_age, max_dt = compute_popularity_frames_for_week(
                df_tx=df_tx,
                df_customers=df_cust,
                target_week=103,
                decay_lambda=0.08,
                lookback_days=28,
                top_k=10,
            )
            self.assertEqual(max_dt, "2020-09-08")

            g_rows = pop_global.orderBy("rank").collect()
            self.assertEqual([r["article_id"] for r in g_rows], ["0108775015", "0108775044"])
            self.assertAlmostEqual(float(g_rows[0]["pop_score"]), 1.0, places=5)
            self.assertAlmostEqual(float(g_rows[1]["pop_score"]), 2.0 * math.exp(-0.8), places=5)

            age_23_30 = pop_age.filter("age_bucket = '23-30'").orderBy("rank").collect()
            self.assertEqual([r["article_id"] for r in age_23_30], ["0108775015", "0108775044"])

    def test_cooccurrence_outfit_filtering_and_basket_cap(self) -> None:
        from pyspark.sql import functions as F

        comp_groups = get_class_mapping_config()["outfit_complementary_groups"]

        # Articles:
        # 0000000001: top
        # 0000000002: pants (complementary to top)
        # 0000000003: top (same class as 01 -> excluded from outfit!)
        # 0000000004: other (excluded from outfit!)
        # 0000000005: eyewear (NOT in outfit_complementary_groups['top']!)
        art_rows = [
            ("0000000001", "top"),
            ("0000000002", "pants"),
            ("0000000003", "top"),
            ("0000000004", "other"),
            ("0000000005", "eyewear"),
        ]
        # Basket 1 (user 0, 2020-09-05, w102): items 1..5 (size 5 -> kept when cap=5)
        # Oversize Basket (user 1, 2020-09-06, w102): 6 distinct items -> dropped when cap=5
        tx_rows = [
            ("2020-09-05", 102, 0, "0000000001"),
            ("2020-09-05", 102, 0, "0000000002"),
            ("2020-09-05", 102, 0, "0000000003"),
            ("2020-09-05", 102, 0, "0000000004"),
            ("2020-09-05", 102, 0, "0000000005"),
            ("2020-09-06", 102, 1, "0000000001"),
            ("2020-09-06", 102, 1, "0000000002"),
            ("2020-09-06", 102, 1, "0000000003"),
            ("2020-09-06", 102, 1, "0000000004"),
            ("2020-09-06", 102, 1, "0000000005"),
            ("2020-09-06", 102, 1, "0000000006"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            art_path = str(Path(tmpdir) / "art.parquet")
            tx_path = str(Path(tmpdir) / "tx.parquet")
            pd.DataFrame(art_rows, columns=["article_id", "detector_class"]).to_parquet(
                art_path, index=False
            )
            pd.DataFrame(
                tx_rows, columns=["t_dat", "week_num", "customer_idx", "article_id"]
            ).to_parquet(tx_path, index=False)

            df_art = self.spark.read.parquet(art_path)
            df_tx = (
                self.spark.read.parquet(tx_path)
                .withColumn("t_dat", F.to_date("t_dat"))
                .withColumn("week_num", F.col("week_num").cast("smallint"))
                .withColumn("customer_idx", F.col("customer_idx").cast("int"))
            )

            cooc_all, cooc_outfit, w_stats = compute_cooccurrence_frames_for_week(
                df_tx=df_tx,
                df_articles=df_art,
                target_week=103,
                complementary_groups=comp_groups,
                lookback_weeks=8,
                max_basket_size=5,
                top_k=20,
                min_cooc=1,
            )
            self.assertEqual(w_stats["total_baskets"], 2)
            self.assertEqual(w_stats["kept_baskets"], 1)
            self.assertEqual(w_stats["dropped_oversize_baskets"], 1)

            # For 0000000001 ('top'), cooc_all has 4 neighbors; cooc_outfit must ONLY have 0000000002 ('pants')
            all_for_01 = {r["co_article_id"] for r in cooc_all.filter("article_id = '0000000001'").collect()}
            self.assertEqual(all_for_01, {"0000000002", "0000000003", "0000000004", "0000000005"})

            out_for_01 = cooc_outfit.filter("article_id = '0000000001'").collect()
            self.assertEqual([r["co_article_id"] for r in out_for_01], ["0000000002"])
            self.assertEqual(out_for_01[0]["co_detector_class"], "pants")


if __name__ == "__main__":
    unittest.main()
