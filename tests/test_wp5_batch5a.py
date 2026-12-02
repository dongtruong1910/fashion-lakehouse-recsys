"""Offline unit tests for WP-5 Batch 5A (TASK-BD-04: Spark Optimizations & Big Data Figures).

Runs completely offline (no Docker required) in < 20s.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pandas as pd

from spark_jobs.experiments.spark_optimizations import (
    compute_skew_pair_statistics,
    plot_bigdata_eda_storage,
    plot_bigdata_spark_optimizations,
    resolve_spark_opt_paths,
    run_exp1_aqe,
    run_exp2_join_strategy,
)
from spark_jobs.spark_session import (
    DEFAULT_POSTGRES_JDBC_PACKAGE,
    build_spark_session,
    resolve_spark_session_options,
)
from src.utils.config import get_paths_config


class TestWP5Batch5ANonSpark(unittest.TestCase):
    def test_resolve_spark_opt_paths_smoke_isolation(self) -> None:
        paths = get_paths_config()
        full_p = resolve_spark_opt_paths(paths, smoke_test=False)
        smoke_p = resolve_spark_opt_paths(paths, smoke_test=True)

        self.assertIn("lakehouse_smoke", str(smoke_p["output_json"]).replace("\\", "/"))
        self.assertIn("lakehouse_smoke", str(smoke_p["fig_eda_storage"]).replace("\\", "/"))
        self.assertIn("lakehouse_smoke", str(smoke_p["fig_spark_opt"]).replace("\\", "/"))
        self.assertNotEqual(smoke_p["output_json"].resolve(), full_p["output_json"].resolve())

        with self.assertRaises(ValueError):
            resolve_spark_opt_paths(
                paths,
                smoke_test=True,
                output_override=str(full_p["output_json"]),
            )

    def test_skew_pair_statistics_calculation(self) -> None:
        # Baskets: 1 singleton (size=1 -> 0 pairs), 2 normal baskets (size=3 -> 3 pairs each, size=4 -> 6 pairs),
        # and 1 skewed mega-basket (size=50 -> 50*49/2 = 1225 pairs).
        baskets = [1, 3, 4, 50]
        stats = compute_skew_pair_statistics(baskets, cap=30)

        self.assertEqual(stats["total_baskets"], 4)
        self.assertEqual(stats["baskets_ge_2"], 3)
        self.assertEqual(stats["baskets_gt_30"], 1)
        self.assertEqual(stats["max_basket_size"], 50)
        self.assertEqual(stats["theoretical_pairs_uncapped"], 3 + 6 + 1225)
        self.assertEqual(stats["theoretical_pairs_capped_30"], 3 + 6)
        expected_red = round((1.0 - 9 / 1234) * 100.0, 4)
        self.assertAlmostEqual(stats["theoretical_pair_reduction_pct"], expected_red, places=3)

    def test_bigdata_figures_generation_offline(self) -> None:
        eda_mock = {
            "dataset_overview": {
                "sales_channel_distribution": {
                    "store_1": {"count": 9408462, "pct": 29.60},
                    "online_2": {"count": 22379862, "pct": 70.40},
                }
            },
            "long_tail_analysis": {
                "gini_sold_articles": 0.7586,
                "top_article_tx_share_pct": {
                    "top_1_pct_articles": 18.63,
                    "top_5_pct_articles": 44.05,
                    "top_10_pct_articles": 60.75,
                    "top_20_pct_articles": 79.11,
                },
            },
        }
        storage_mock = {
            "summary": {
                "total_raw_csv_mb": 3558.41,
                "total_delta_bronze_mb": 910.62,
                "total_delta_silver_mb": 444.50,
                "compression_ratios": {
                    "raw_csv_to_delta_bronze": 3.91,
                    "raw_csv_to_delta_silver": 8.01,
                },
            },
            "raw_csv_tables": {
                "articles": {"size_mb": 34.45},
                "customers": {"size_mb": 197.54},
                "transactions": {"size_mb": 3326.42},
            },
            "delta_bronze_tables": {
                "articles": {"size_mb": 5.67},
                "customers": {"size_mb": 161.31},
                "transactions": {"size_mb": 743.64},
            },
            "delta_silver_tables": {
                "articles": {"size_mb": 5.72},
                "customers": {"size_mb": 88.90},
                "customer_mapping": {"size_mb": 85.24},
                "transactions": {"size_mb": 264.63},
            },
        }
        exp_mock = {
            "run_mode": "smoke_test",
            "hardware": {"driver_memory": "2g", "ram_total_gb": 16.0},
            "exp1_aqe": {
                "aqe_off": {"elapsed_sec": 4.2, "post_shuffle_partitions": 200},
                "aqe_on": {"elapsed_sec": 2.1, "post_shuffle_partitions": 4},
                "speedup_x": 2.0,
            },
            "exp2_join_strategy": {
                "sort_merge_join": {"elapsed_sec": 5.5, "verified_plan_operator": "SortMergeJoin"},
                "broadcast_hash_join": {"elapsed_sec": 1.8, "verified_plan_operator": "BroadcastHashJoin"},
                "speedup_x": 3.06,
            },
            "exp3_skew_basket_cap": {
                "skew_statistics": {"max_basket_size": 120},
                "uncapped": {"elapsed_sec": 8.4},
                "capped_30": {"elapsed_sec": 2.8},
                "pair_reduction_pct": 25.4,
                "speedup_x": 3.0,
            },
            "exp4_storage_zorder": {
                "zorder_point_lookup_benchmark": {
                    "plain_parquet": {"avg_point_lookup_sec": 0.42, "parquet_file_count": 8},
                    "delta_unoptimized": {"avg_point_lookup_sec": 0.38, "parquet_file_count": 8},
                    "delta_zordered": {"avg_point_lookup_sec": 0.19, "parquet_file_count": 1},
                    "zorder_speedup_vs_parquet_x": 2.21,
                }
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = plot_bigdata_eda_storage(eda_mock, storage_mock, Path(tmpdir) / "eda_storage.png")
            p2 = plot_bigdata_spark_optimizations(exp_mock, Path(tmpdir) / "spark_opt.png")
            self.assertTrue(p1.exists())
            self.assertTrue(p2.exists())
            self.assertGreater(p1.stat().st_size, 5 * 1024)
            self.assertGreater(p2.stat().st_size, 5 * 1024)

    def test_build_spark_session_accepts_jdbc_and_driver_memory(self) -> None:
        # Backwards-compatible default call
        opts_default = resolve_spark_session_options(app_name="LegacyJob", include_kafka=False)
        self.assertEqual(opts_default["app_name"], "LegacyJob")
        self.assertFalse(any("kafka" in p for p in opts_default["packages"]))
        self.assertFalse(any("postgresql" in p for p in opts_default["packages"]))

        # New JDBC + driver_memory + extra_conf arguments
        opts_jdbc = resolve_spark_session_options(
            app_name="JdbcJob",
            include_kafka=True,
            include_jdbc=True,
            driver_memory="3g",
            extra_conf={"spark.sql.shuffle.partitions": "16"},
        )
        self.assertEqual(opts_jdbc["driver_memory"], "3g")
        self.assertEqual(opts_jdbc["executor_memory"], "3g")
        self.assertIn(DEFAULT_POSTGRES_JDBC_PACKAGE, opts_jdbc["packages"])
        self.assertTrue(any("kafka" in p for p in opts_jdbc["packages"]))
        self.assertEqual(opts_jdbc["spark_conf"]["spark.sql.shuffle.partitions"], "16")

        # Environment variable fallback SPARK_DRIVER_MEMORY
        with mock.patch.dict(os.environ, {"SPARK_DRIVER_MEMORY": "4g"}):
            opts_env = resolve_spark_session_options(app_name="EnvJob")
            self.assertEqual(opts_env["driver_memory"], "4g")


class TestWP5Batch5ASparkMini(unittest.TestCase):
    spark = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.spark = build_spark_session(
            app_name="Test_WP5_Batch5A_Mini",
            driver_memory="2g",
            extra_conf={"spark.sql.shuffle.partitions": "8"},
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.spark is not None:
            cls.spark.stop()
            cls.spark = None

    def test_aqe_and_broadcast_mini_spark(self) -> None:
        from pyspark.sql import functions as F

        art_rows = [
            (f"{1000000 + i:010d}", ["top", "pants", "dress", "shoe"][i % 4], "Garment Upper body")
            for i in range(1, 21)
        ]
        tx_rows = [
            (
                i % 15,
                f"{1000000 + (i % 20) + 1:010d}",
                float(0.015 + (i % 5) * 0.005),
                1 if i % 3 == 0 else 2,
            )
            for i in range(100)
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            art_path = str(Path(tmpdir) / "articles.parquet")
            tx_path = str(Path(tmpdir) / "tx.parquet")
            pd.DataFrame(
                art_rows, columns=["article_id", "detector_class", "product_group_name"]
            ).to_parquet(art_path, index=False)
            pd.DataFrame(
                tx_rows, columns=["customer_idx", "article_id", "price", "sales_channel_id"]
            ).to_parquet(tx_path, index=False)

            df_art = self.spark.read.parquet(art_path)
            df_tx = self.spark.read.parquet(tx_path).withColumn("price", F.col("price").cast("float"))

            exp1 = run_exp1_aqe(self.spark, df_tx, df_art, shuffle_partitions=16, num_runs=1)
            self.assertTrue(exp1["results_match"])
            self.assertEqual(exp1["aqe_off"]["result_rows"], exp1["aqe_on"]["result_rows"])
            self.assertEqual(exp1["aqe_off"]["total_tx_checksum"], 100)
            self.assertEqual(exp1["aqe_on"]["total_tx_checksum"], 100)
            self.assertLessEqual(
                exp1["aqe_on"]["post_shuffle_partitions"],
                exp1["aqe_off"]["post_shuffle_partitions"],
            )

            exp2 = run_exp2_join_strategy(self.spark, df_tx, df_art, num_runs=1)
            self.assertTrue(exp2["results_match"])
            self.assertEqual(exp2["sort_merge_join"]["verified_plan_operator"], "SortMergeJoin")
            self.assertEqual(exp2["broadcast_hash_join"]["verified_plan_operator"], "BroadcastHashJoin")
            self.assertEqual(exp2["sort_merge_join"]["total_tx_checksum"], 100)
            self.assertEqual(exp2["broadcast_hash_join"]["total_tx_checksum"], 100)


if __name__ == "__main__":
    unittest.main()
