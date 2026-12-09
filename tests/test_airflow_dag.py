"""Offline unit tests for Apache Airflow Medallion Lakehouse DAG (Big Data Part 4)."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

from dags.fashion_lakehouse_dag import (
    DAG_EDGES,
    DAG_ID,
    build_task_shell_command,
    verify_lakehouse_outputs_callable,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestAirflowLakehouseDAG(unittest.TestCase):
    def test_dag_file_parses_cleanly_and_declares_id(self) -> None:
        dag_path = REPO_ROOT / "dags" / "fashion_lakehouse_dag.py"
        self.assertTrue(dag_path.exists())
        tree = ast.parse(dag_path.read_text(encoding="utf-8"))
        self.assertIsNotNone(tree)
        self.assertEqual(DAG_ID, "fashion_lakehouse_medallion_pipeline")

    def test_dag_topology_is_acyclic_and_covers_all_10_tasks(self) -> None:
        nodes = {u for u, _ in DAG_EDGES} | {v for _, v in DAG_EDGES}
        expected_nodes = {
            "validate_raw_sources",
            "ingest_bronze_csv",
            "ingest_oltp_jdbc",
            "clean_silver_delta",
            "spark_eda_stats",
            "build_gold_popularity",
            "build_gold_cooccurrence",
            "train_spark_als",
            "sync_gold_to_redis",
            "verify_lakehouse_outputs",
        }
        self.assertEqual(nodes, expected_nodes)

        # Kahn's topological sort confirms strict DAG (0 cycles)
        indeg: dict[str, int] = {n: 0 for n in nodes}
        adj: dict[str, list[str]] = {n: [] for n in nodes}
        for u, v in DAG_EDGES:
            adj[u].append(v)
            indeg[v] += 1

        queue = [n for n, d in indeg.items() if d == 0]
        self.assertEqual(queue, ["validate_raw_sources"])
        visited: list[str] = []
        while queue:
            cur = queue.pop(0)
            visited.append(cur)
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    queue.append(nxt)
        self.assertEqual(len(visited), len(expected_nodes))
        self.assertEqual(visited[-1], "verify_lakehouse_outputs")

    def test_smoke_commands_always_enforce_smoke_isolation(self) -> None:
        bash_tasks = [
            "ingest_bronze_csv",
            "ingest_oltp_jdbc",
            "clean_silver_delta",
            "spark_eda_stats",
            "build_gold_popularity",
            "build_gold_cooccurrence",
            "train_spark_als",
            "sync_gold_to_redis",
        ]
        for task_id in bash_tasks:
            cmd = build_task_shell_command(task_id, mode="smoke", project_root="/opt/project")
            self.assertIn("--smoke-test", cmd, f"{task_id} must enforce --smoke-test in smoke mode")

        jdbc_smoke = build_task_shell_command("ingest_oltp_jdbc", mode="smoke")
        self.assertIn("--seed-demo-row", jdbc_smoke)

        pop_full = build_task_shell_command("build_gold_popularity", mode="full")
        self.assertNotIn("--smoke-test", pop_full)
        self.assertIn("--target-weeks 103 104", pop_full)

        with self.assertRaises(ValueError):
            build_task_shell_command("ingest_bronze_csv", mode="invalid")

    def test_verify_lakehouse_outputs_detects_missing_delta_logs(self) -> None:
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch("dags.fashion_lakehouse_dag.DEFAULT_PROJECT_ROOT", tmpdir):
                with self.assertRaises(RuntimeError):
                    verify_lakehouse_outputs_callable(params={"mode": "smoke"})


if __name__ == "__main__":
    unittest.main()
