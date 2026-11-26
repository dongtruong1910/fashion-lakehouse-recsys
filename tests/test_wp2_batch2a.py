"""Offline unit tests for WP-2 Batch 2A (TASK-CV-04A: Fashionpedia 12-Class Converter & GATE-CV-2 Eval)."""

from __future__ import annotations

from pathlib import Path
import unittest

from PIL import Image

from src.cv.detector import GarmentDetector, resolve_detector_class_from_model_names
from src.cv.eval_detector_zeroshot import (
    _build_prompt_dataset_yaml,
    evaluate_gate_cv2,
    resolve_detector_eval_output_path,
)
from src.cv.prepare_fashionpedia import (
    build_fp_id_to_detector_id_map,
    load_fashionpedia_category_names,
    resolve_fashionpedia_output_dir,
    xyxy_to_yolo_norm,
)
from src.utils.config import get_class_mapping_config, get_paths_config

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestBatch2AFashionpediaAndDetector(unittest.TestCase):
    def test_fashionpedia_46_to_12_class_mapping(self) -> None:
        infos_path = REPO_ROOT / "data" / "raw" / "fashionpedia" / "dataset_infos.json"
        fp_names = load_fashionpedia_category_names(infos_path)
        self.assertEqual(len(fp_names), 46)

        class_cfg = get_class_mapping_config()
        mapping = build_fp_id_to_detector_id_map(fp_names, class_cfg)
        self.assertEqual(len(mapping), 21)

        name_to_fp_id = {name: i for i, name in enumerate(fp_names)}
        self.assertEqual(mapping[name_to_fp_id["shirt, blouse"]], 0)
        self.assertEqual(mapping[name_to_fp_id["jacket"]], 1)
        self.assertEqual(mapping[name_to_fp_id["jumpsuit"]], 5)
        self.assertEqual(mapping[name_to_fp_id["glasses"]], 9)
        self.assertEqual(mapping[name_to_fp_id["tie"]], 10)
        self.assertEqual(mapping[name_to_fp_id["belt"]], 11)

        for excluded in ("collar", "sleeve", "pocket", "zipper", "sock", "watch"):
            self.assertNotIn(name_to_fp_id[excluded], mapping)

    def test_xyxy_to_yolo_norm_conversion_and_clamping(self) -> None:
        # Verified real Fashionpedia row sample: W=682, H=1024, bbox=[280.0, 902.0, 343.0, 944.0]
        res = xyxy_to_yolo_norm([280.0, 902.0, 343.0, 944.0], img_w=682, img_h=1024)
        self.assertIsNotNone(res)
        assert res is not None
        cx, cy, bw, bh = res
        self.assertAlmostEqual(cx, 311.5 / 682.0, places=6)
        self.assertAlmostEqual(cy, 923.0 / 1024.0, places=6)
        self.assertAlmostEqual(bw, 63.0 / 682.0, places=6)
        self.assertAlmostEqual(bh, 42.0 / 1024.0, places=6)

        # Coordinates slightly outside [0, W] / [0, H] must clamp safely to [0, 1]
        clamped = xyxy_to_yolo_norm([-10.0, 20.0, 700.0, 1050.0], img_w=682, img_h=1024)
        self.assertIsNotNone(clamped)
        assert clamped is not None
        self.assertAlmostEqual(clamped[0], 0.5, places=6)
        self.assertAlmostEqual(clamped[2], 1.0, places=6)
        self.assertAlmostEqual(clamped[3], (1024.0 - 20.0) / 1024.0, places=6)

        # Degenerate boxes (x2 <= x1 or width <= 1.0 px) must return None
        self.assertIsNone(xyxy_to_yolo_norm([100.0, 100.0, 100.0, 200.0], 682, 1024))
        self.assertIsNone(xyxy_to_yolo_norm([100.0, 100.0, 100.8, 200.0], 682, 1024))
        self.assertIsNone(xyxy_to_yolo_norm([200.0, 100.0, 150.0, 200.0], 682, 1024))

    def test_smoke_isolation_fashionpedia_and_eval(self) -> None:
        paths = get_paths_config()
        smoke_dir = resolve_fashionpedia_output_dir(paths, smoke_test=True, output_override=None)
        prod_dir = resolve_fashionpedia_output_dir(paths, smoke_test=False, output_override=None)
        self.assertIn("lakehouse_smoke", str(smoke_dir))
        self.assertIn("splits", str(prod_dir))

        with self.assertRaises(ValueError):
            resolve_fashionpedia_output_dir(
                paths, smoke_test=True, output_override="data/splits/fashionpedia_yolo_val"
            )

        smoke_eval = resolve_detector_eval_output_path(paths, smoke_test=True)
        prod_eval = resolve_detector_eval_output_path(paths, smoke_test=False)
        self.assertIn("lakehouse_smoke", str(smoke_eval))
        self.assertNotEqual(smoke_eval.resolve(), prod_eval.resolve())
        with self.assertRaises(ValueError):
            resolve_detector_eval_output_path(
                paths, smoke_test=True, output_override=str(prod_eval)
            )

    def test_gate_cv2_decision_logic(self) -> None:
        low_acc = evaluate_gate_cv2(best_map50=0.449, p95_latency_ms=15.0)
        self.assertTrue(low_acc["trigger_train_yolo11m"])
        self.assertTrue(low_acc["failed_accuracy_threshold"])
        self.assertFalse(low_acc["failed_latency_threshold"])

        high_lat = evaluate_gate_cv2(best_map50=0.60, p95_latency_ms=50.1)
        self.assertTrue(high_lat["trigger_train_yolo11m"])
        self.assertFalse(high_lat["failed_accuracy_threshold"])
        self.assertTrue(high_lat["failed_latency_threshold"])

        passing = evaluate_gate_cv2(best_map50=0.45, p95_latency_ms=50.0)
        self.assertFalse(passing["trigger_train_yolo11m"])
        self.assertEqual(passing["recommended_action"], "KEEP_ZEROSHOT_DETECTOR")

    def test_detector_crop_box_and_a04_guard(self) -> None:
        img = Image.new("RGB", (100, 200), color=(255, 0, 0))
        cropped = GarmentDetector.crop_box(img, (-25.0, 10.0, 140.0, 250.0))
        self.assertEqual(cropped.size, (100, 190))

        fashion12 = {int(k): v for k, v in get_class_mapping_config()["detector_classes"].items()}
        with self.assertRaises(RuntimeError):
            resolve_detector_class_from_model_names(0, {0: "person", 24: "backpack"}, fashion12)

    def test_prompt_dataset_yaml_overrides_names_for_world_validator(self) -> None:
        import tempfile
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.yaml"
            base.write_text(
                yaml.safe_dump({"path": tmp, "train": "images/val", "val": "images/val", "names": {0: "top"}}),
                encoding="utf-8",
            )
            out = _build_prompt_dataset_yaml(base, ["shirt, t-shirt", "jacket, coat"], Path(tmp) / "desc.yaml")
            loaded = yaml.safe_load(out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["names"], {0: "shirt, t-shirt", 1: "jacket, coat"})


if __name__ == "__main__":
    unittest.main()
