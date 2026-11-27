"""Offline unit tests for WP-3 Batch 3A (TASK-REC-02 ALS & TASK-REC-03 Candidate Features)."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from spark_jobs.batch.b5_als_model import compute_als_topk_batch, resolve_als_io_paths
from src.recsys.baselines import merge_candidate_sources_balanced
from src.recsys.build_candidate_features import (
    read_delta_active_parquet,
    resolve_candidate_features_paths,
)
from src.recsys.lgbm_ranker import FEATURE_COLUMNS, prepare_lgbm_query_frame
from src.utils.config import get_paths_config
from src.utils.id_utils import validate_no_temporal_leakage


class TestBatch3AALSAndCandidateFeatures(unittest.TestCase):
    def test_read_delta_active_parquet_respects_remove_tombstones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t_dir = Path(tmp) / "delta_tbl"
            log_dir = t_dir / "_delta_log"
            part_dir = t_dir / "target_week=103"
            log_dir.mkdir(parents=True)
            part_dir.mkdir(parents=True)

            pq.write_table(pa.table({"val": [1, 2]}), part_dir / "f1.parquet")
            pq.write_table(pa.table({"val": [99]}), part_dir / "f2.parquet")

            (log_dir / "00000000000000000000.json").write_text(
                json.dumps(
                    {
                        "add": {
                            "path": "target_week=103/f1.parquet",
                            "partitionValues": {"target_week": "103"},
                        }
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (log_dir / "00000000000000000001.json").write_text(
                "\n".join(
                    [
                        json.dumps({"remove": {"path": "target_week=103/f1.parquet"}}),
                        json.dumps(
                            {
                                "add": {
                                    "path": "target_week=103/f2.parquet",
                                    "partitionValues": {"target_week": "103"},
                                }
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            df = read_delta_active_parquet(t_dir, partition_filter={"target_week": 103})
            self.assertEqual(df["val"].tolist(), [99])
            self.assertEqual(df["target_week"].tolist(), [103])

    def test_als_topk_batch_exact_parity_with_numpy(self) -> None:
        rng = np.random.default_rng(42)
        u_ids = [10, 20, 30]
        u_fac = rng.standard_normal((3, 16)).astype(np.float32)
        i_ids = [f"{100000 + i:010d}" for i in range(40)]
        i_fac = rng.standard_normal((40, 16)).astype(np.float32)

        top_items, top_scores = compute_als_topk_batch(
            user_ids=u_ids,
            user_factors=u_fac,
            item_ids=i_ids,
            item_factors=i_fac,
            top_k=10,
            batch_size=2,
            device="cpu",
        )
        expected_scores = u_fac @ i_fac.T
        for row_idx, uid in enumerate(u_ids):
            self.assertEqual(len(top_items[uid]), 10)
            self.assertTrue(all(len(a) == 10 and a.startswith("0") for a in top_items[uid]))
            top_idx_np = np.argsort(-expected_scores[row_idx])[:10]
            expected_ids = [i_ids[j] for j in top_idx_np]
            self.assertEqual(top_items[uid], expected_ids)
            np.testing.assert_allclose(
                top_scores[uid], expected_scores[row_idx, top_idx_np], atol=1e-5
            )

    def test_balanced_candidate_merge_quotas_and_ranks(self) -> None:
        rep = [f"{i:010d}" for i in range(1, 6)]  # 5 items
        cooc = [f"{1000 + i:010d}" for i in range(100)]
        als = [f"{2000 + i:010d}" for i in range(100)]
        age = [f"{3000 + i:010d}" for i in range(100)]
        # Make item 1 appear in both rep (rank 1) and als (rank 5)
        als[4] = rep[0]

        merged = merge_candidate_sources_balanced(
            repurchase_items=rep,
            cooccurrence_items=cooc,
            als_items=als,
            age_popular_items=age,
            max_candidates=100,
        )
        self.assertEqual(len(merged), 100)
        ids = [str(r["article_id"]) for r in merged]
        self.assertEqual(len(set(ids)), 100)

        # Ensure diversity: cooc did not starve als or age_pop
        als_count = sum(1 for r in merged if int(r["src_als_rank"]) < 999)
        age_count = sum(1 for r in merged if int(r["src_age_pop_rank"]) < 999)
        self.assertGreaterEqual(als_count, 30)
        self.assertGreaterEqual(age_count, 35)

        first = merged[0]
        self.assertEqual(first["src_repurchase_rank"], 1)
        self.assertEqual(first["src_als_rank"], 5)
        self.assertEqual(first["src_count"], 2)

    def test_candidate_features_schema_24_cols_and_lgbm_compat(self) -> None:
        rows = []
        for w in (102, 103):
            for u in (1, 2):
                for idx in range(5):
                    rec: dict[str, object] = {
                        "target_week": w,
                        "customer_idx": u,
                        "article_id": f"{100000 + idx:010d}",
                        "label": 1 if idx == 0 else 0,
                    }
                    for col in FEATURE_COLUMNS:
                        rec[col] = 0 if ("rank" in col or "cnt" in col or "_no" in col or "_code" in col or "sales" in col or "age" in col or "tx" in col or "count" in col or "days" in col) else 0.1
                    rows.append(rec)

        df = pd.DataFrame(rows)
        self.assertEqual(len(df.columns), 28)
        sorted_df, groups = prepare_lgbm_query_frame(df, drop_all_zero_groups=False)
        self.assertEqual(groups.tolist(), [5, 5, 5, 5])
        self.assertEqual(len(sorted_df), 20)
        for col in FEATURE_COLUMNS:
            self.assertTrue(np.isfinite(sorted_df[col].to_numpy(dtype=np.float64)).all())

    def test_temporal_leakage_guard_in_als_and_features(self) -> None:
        # Week 103 starts 2020-09-09; any date >= 2020-09-09 must raise ValueError
        validate_no_temporal_leakage(date(2020, 9, 8), target_week_num=103)
        with self.assertRaises(ValueError):
            validate_no_temporal_leakage(date(2020, 9, 9), target_week_num=103)

    def test_smoke_isolation_batch3a(self) -> None:
        paths = get_paths_config()
        als_smoke = resolve_als_io_paths(paths, smoke_test=True)
        als_prod = resolve_als_io_paths(paths, smoke_test=False)
        self.assertIn("lakehouse_smoke", als_smoke["gold_als_user_factors"])
        with self.assertRaises(ValueError):
            resolve_als_io_paths(paths, smoke_test=True, output_override=als_prod["report_path"])

        cf_smoke = resolve_candidate_features_paths(paths, smoke_test=True)
        cf_prod = resolve_candidate_features_paths(paths, smoke_test=False)
        self.assertIn("lakehouse_smoke", cf_smoke["gold_candidate_features"])
        with self.assertRaises(ValueError):
            resolve_candidate_features_paths(paths, smoke_test=True, output_override=cf_prod["report_path"])


if __name__ == "__main__":
    unittest.main()
