"""Offline unit tests for WP-2 Batch 2B (TASK-CV-04B: YOLO11m Colab Pipeline, ONNX Export & Detector Comparison)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from src.cv.detector import GarmentDetector
from src.cv.eval_detector_finetuned import (
    build_detector_comparison_summary,
    compute_conf_sweep_from_scores,
    resolve_finetuned_eval_output_path,
)
from src.utils.config import get_class_mapping_config, get_paths_config

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestBatch2BYOLO11AndONNX(unittest.TestCase):
    def test_detector_comparison_summary_and_deltas(self) -> None:
        classes = [
            "top",
            "outerwear",
            "pants",
            "shorts",
            "skirt",
            "dress",
            "shoe",
            "bag",
            "hat",
            "eyewear",
            "scarf_tie",
            "belt",
        ]
        zs_per_cls = {c: 0.40 for c in classes}
        zs_per_cls["top"] = 0.19
        zs_per_cls["scarf_tie"] = 0.08

        zeroshot_report = {
            "configs": {
                "canonical_12": {
                    "map50": 0.485,
                    "map50_95": 0.331,
                    "precision": 0.579,
                    "recall": 0.496,
                    "per_class_ap50": zs_per_cls,
                },
                "descriptive_12": {
                    "map50": 0.484,
                    "map50_95": 0.327,
                    "precision": 0.510,
                    "recall": 0.535,
                    "per_class_ap50": zs_per_cls,
                },
            },
            "best_config": {"name": "canonical_12"},
            "single_image_latency": {"p50_ms": 12.3, "p95_ms": 19.1, "fps": 69.2, "peak_vram_mb": 80.1},
        }

        pt_per_cls = {c: 0.60 for c in classes}
        pt_per_cls["top"] = 0.64  # +0.45 delta
        pt_per_cls["scarf_tie"] = 0.48  # +0.40 delta

        pt_eval = {
            "map50": 0.650,
            "map50_95": 0.480,
            "precision": 0.710,
            "recall": 0.620,
            "model_size_mb": 39.2,
            "per_class_ap50": pt_per_cls,
            "single_image_latency": {"p50_ms": 10.1, "p95_ms": 14.2, "fps": 92.0, "peak_vram_mb": 110.5},
        }
        onnx_eval = {
            "map50": 0.649,
            "map50_95": 0.479,
            "precision": 0.708,
            "recall": 0.618,
            "model_size_mb": 38.8,
            "dtype": "float16",
            "provider": "CUDAExecutionProvider",
            "per_class_ap50": pt_per_cls,
            "single_image_latency": {"p50_ms": 7.5, "p95_ms": 11.4, "fps": 125.0, "peak_vram_mb": 190.0},
        }

        summary = build_detector_comparison_summary(zeroshot_report, pt_eval, onnx_eval)
        self.assertAlmostEqual(summary["delta_map50"], 0.165, places=6)
        self.assertAlmostEqual(summary["delta_map50_95"], 0.149, places=6)
        self.assertEqual(len(summary["per_class_delta_ap50"]), 12)
        self.assertAlmostEqual(summary["per_class_delta_ap50"]["top"], 0.45, places=6)
        self.assertAlmostEqual(summary["per_class_delta_ap50"]["scarf_tie"], 0.40, places=6)
        self.assertEqual(summary["top_improved_classes"][0]["class_name"], "top")
        self.assertEqual(summary["top_improved_classes"][1]["class_name"], "scarf_tie")
        self.assertIn("yolo11m_finetuned_onnx_fp16", summary["models"])
        self.assertTrue(summary["gate_cv2_acceptance"]["passed"])
        self.assertEqual(summary["gate_cv2_acceptance"]["provider"], "CUDAExecutionProvider")
        self.assertEqual(summary["gate_cv2_acceptance"]["dtype"], "float16")

        sweep = compute_conf_sweep_from_scores([[0.9, 0.26, 0.16], []], thresholds=[0.15, 0.28, 0.45])
        self.assertEqual([row["avg_detections_per_image"] for row in sweep], [1.5, 0.5, 0.5])
        self.assertEqual([row["zero_detection_image_ratio"] for row in sweep], [0.5, 0.5, 0.5])

    def test_finetuned_eval_smoke_isolation(self) -> None:
        paths = get_paths_config()
        smoke_out = resolve_finetuned_eval_output_path(paths, smoke_test=True, output_override=None)
        prod_out = resolve_finetuned_eval_output_path(paths, smoke_test=False, output_override=None)
        self.assertIn("lakehouse_smoke", str(smoke_out))
        self.assertEqual(prod_out.name, "detector_comparison.json")

        with self.assertRaises(ValueError):
            resolve_finetuned_eval_output_path(paths, smoke_test=True, output_override=str(prod_out))

    def test_colab_yolo11_notebook_structure_and_safety(self) -> None:
        nb_path = REPO_ROOT / "colab" / "train_yolo11_fashionpedia.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual(len(nb.get("cells", [])), 5)

        full_source = "\n".join(
            "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else str(cell.get("source", ""))
            for cell in nb["cells"]
        )
        for token in (
            "prepare_fashionpedia.py",
            "yolo11m.pt",
            "export_onnx.py",
            "eval_detector_finetuned.py",
            "can_run_onnx_cuda_fp16",
            "onnxruntime-gpu>=1.20,<1.27",
            "drive_best_pt",
            "runtime.unassign()",
            "finally:",
        ):
            self.assertIn(token, full_source)

        # Ensure runtime.unassign() specifically appears inside a finally block
        cell3_src = "".join(nb["cells"][3]["source"])
        self.assertIn("finally:", cell3_src)
        finally_tail = cell3_src.split("finally:", 1)[1]
        self.assertIn("runtime.unassign()", finally_tail)

    def test_garment_detector_custom_prompts_and_unload(self) -> None:
        with self.assertRaises(ValueError):
            GarmentDetector(custom_prompts=["top", "pants"])  # != 12 classes

        prompts_12 = [f"custom_{i}" for i in range(12)]
        det = GarmentDetector(custom_prompts=prompts_12, device="cpu")
        assert det.custom_prompts is not None
        canonical_map = {int(k): str(v) for k, v in get_class_mapping_config()["detector_classes"].items()}
        prompt_to_canonical = {prompt: canonical_map[idx] for idx, prompt in enumerate(det.custom_prompts)}
        self.assertEqual(prompt_to_canonical["custom_0"], "top")
        self.assertEqual(prompt_to_canonical["custom_11"], "belt")

        det._model = object()
        det.unload()
        self.assertIsNone(det._model)


if __name__ == "__main__":
    unittest.main()
