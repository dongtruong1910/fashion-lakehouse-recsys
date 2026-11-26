"""TASK-CV-04A: Evaluate Zero-Shot Garment Detector (`yolov8s-worldv2.pt`) on Fashionpedia 12-Class Val Set (`GATE-CV-2`).

Compares two prompt configurations (`canonical_12` vs `descriptive_12`), measures `mAP@50`,
`mAP@50:95`, `per_class_ap50` across all 12 classes, and single-image (`batch=1`) inference latency.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.cv.detector import DEFAULT_ZEROSHOT_PROMPTS
from src.utils.config import get_class_mapping_config, get_model_config, get_paths_config
from src.utils.seed import seed_everything


def resolve_detector_eval_output_path(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> Path:
    """Resolve isolated smoke output vs production report path (Finding A03)."""
    prod_out = Path(paths["reports"]["tables_dir"]) / "detector_zeroshot_eval.json"
    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_out = smoke_base / "reports" / "detector_zeroshot_eval_smoke.json"

    if not smoke_test:
        return Path(output_override) if output_override else prod_out

    out_path = Path(output_override) if output_override else smoke_out
    if out_path.resolve() == prod_out.resolve():
        raise ValueError(
            f"Safety violation (A03): smoke run cannot overwrite production report '{prod_out}'."
        )
    return out_path


def evaluate_gate_cv2(
    best_map50: float,
    p95_latency_ms: float,
    map50_threshold: float = 0.45,
    latency_threshold_ms: float = 50.0,
) -> dict[str, Any]:
    """Evaluate `GATE-CV-2` decision criterion: train YOLO11m if mAP@50 < 0.45 or p95 > 50 ms."""
    failed_acc = float(best_map50) < float(map50_threshold)
    failed_lat = float(p95_latency_ms) > float(latency_threshold_ms)
    triggered = failed_acc or failed_lat
    return {
        "best_map50": round(float(best_map50), 6),
        "p95_latency_ms": round(float(p95_latency_ms), 3),
        "map50_threshold": float(map50_threshold),
        "latency_threshold_ms": float(latency_threshold_ms),
        "failed_accuracy_threshold": failed_acc,
        "failed_latency_threshold": failed_lat,
        "trigger_train_yolo11m": triggered,
        "recommended_action": "TRAIN_YOLO11M_ON_COLAB" if triggered else "KEEP_ZEROSHOT_DETECTOR",
    }


def extract_per_class_ap50(
    ap50_values: Sequence[float],
    ap_class_indices: Sequence[int],
    id_to_class: dict[int, str],
) -> dict[str, float]:
    """Map Ultralytics `metrics.box.ap50` and `ap_class_index` onto all 12 canonical class names."""
    per_class: dict[str, float] = {id_to_class[cid]: 0.0 for cid in sorted(id_to_class)}
    for cid, ap_val in zip(ap_class_indices, ap50_values):
        cls_name = id_to_class.get(int(cid))
        if cls_name is not None:
            per_class[cls_name] = round(float(ap_val), 6)
    return per_class


def _resolve_weights_path(weights_arg: str | None, default_name: str) -> Path:
    raw = Path(weights_arg) if weights_arg else Path("models") / Path(default_name).name
    if not raw.exists() and len(raw.parts) == 1:
        cand = Path("models") / raw.name
        if cand.parent.exists():
            return cand
    raw.parent.mkdir(parents=True, exist_ok=True)
    return raw


def _build_prompt_dataset_yaml(
    base_yaml: Path,
    prompts: Sequence[str],
    out_yaml: Path,
) -> Path:
    """Write a temporary dataset YAML with `names` set to `prompts` so Ultralytics WorldValidator uses them."""
    import yaml

    cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    cfg["names"] = {int(i): str(p) for i, p in enumerate(prompts)}
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )
    return out_yaml


def _collect_val_images(dataset_yaml: Path) -> list[Path]:
    import yaml

    cfg = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    val_dir = root / str(cfg.get("val", "images/val"))
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted(p for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)


def _fp16_ultralytics_kwargs(use_cuda: bool) -> dict[str, Any]:
    """Use `quantize=16` on Ultralytics >=8.4 (or `half=True` on older versions) without warning spam."""
    if not use_cuda:
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}


def _measure_single_image_latency(
    weights_path: Path,
    prompts: list[str],
    image_paths: list[Path],
    conf_threshold: float,
    iou_threshold: float,
    imgsz: int,
    device: str,
    use_cuda: bool,
    limit: int,
    seed: int,
    warmup_count: int = 10,
) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    rng = np.random.default_rng(seed)
    n_sample = min(int(limit), len(image_paths))
    chosen_idx = sorted(rng.choice(len(image_paths), size=n_sample, replace=False).tolist())
    chosen_paths = [image_paths[i] for i in chosen_idx]

    pil_images: list[Image.Image] = []
    for p in chosen_paths:
        with Image.open(p) as im:
            pil_images.append(im.convert("RGB"))

    model = YOLO(str(weights_path))
    if hasattr(model, "set_classes"):
        model.set_classes(prompts)

    fp16_kw = _fp16_ultralytics_kwargs(use_cuda)
    n_warmup = min(warmup_count, len(pil_images))
    for im in pil_images[:n_warmup]:
        model.predict(
            source=im,
            imgsz=imgsz,
            conf=conf_threshold,
            iou=iou_threshold,
            device=device,
            verbose=False,
            **fp16_kw,
        )

    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    det_counts: list[int] = []
    zero_det_images = 0

    for im in pil_images:
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(
            source=im,
            imgsz=imgsz,
            conf=conf_threshold,
            iou=iou_threshold,
            device=device,
            verbose=False,
            **fp16_kw,
        )
        if use_cuda:
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        n_det = len(res[0].boxes) if res and res[0].boxes is not None else 0
        det_counts.append(n_det)
        if n_det == 0:
            zero_det_images += 1

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if use_cuda else 0.0
    )
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"

    del model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "num_images": len(pil_images),
        "warmup_images": n_warmup,
        "batch_size": 1,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "fps": round(1000.0 / max(1e-6, mean_ms), 2),
        "avg_detections_per_image": round(float(np.mean(det_counts)), 3),
        "zero_detection_image_ratio": round(zero_det_images / float(len(pil_images)), 4),
        "peak_vram_mb": peak_vram_mb,
        "device_name": device_name,
        "dtype": "float16" if use_cuda else "float32",
    }


def run_detector_zeroshot_eval(
    dataset_yaml: str | None = None,
    weights_path: str | None = None,
    batch_size: int = 16,
    latency_num_images: int = 200,
    smoke_test: bool = False,
    output_override: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot YOLO-World on 12-class Fashionpedia val set across 2 prompt configs."""
    import torch
    from ultralytics import YOLO

    t_start = time.perf_counter()
    paths = get_paths_config()
    model_cfg = get_model_config()
    class_cfg = get_class_mapping_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    det_cfg = model_cfg["cv"]["detector"]
    id_to_class = {int(k): str(v) for k, v in class_cfg["detector_classes"].items()}

    use_cuda = (device is None or device.startswith("cuda")) and torch.cuda.is_available()
    resolved_device = device or ("0" if use_cuda else "cpu")

    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    if dataset_yaml:
        yaml_path = Path(dataset_yaml)
    elif smoke_test:
        yaml_path = smoke_base / "fashionpedia_yolo_smoke" / "dataset.yaml"
    else:
        yaml_path = Path(paths["splits"]["hm_product_split"]).parent / "fashionpedia_yolo_val" / "dataset.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Missing Fashionpedia YOLO dataset.yaml at '{yaml_path}'. Run prepare_fashionpedia.py first."
        )

    out_path = resolve_detector_eval_output_path(
        paths, smoke_test=smoke_test, output_override=output_override
    )
    resolved_weights = _resolve_weights_path(weights_path, str(det_cfg["zeroshot_model"]))

    val_images = _collect_val_images(yaml_path)
    if not val_images:
        raise RuntimeError(f"No validation images found via '{yaml_path}'.")

    prompt_configs: dict[str, list[str]] = {
        "canonical_12": [id_to_class[i] for i in sorted(id_to_class)],
        "descriptive_12": [DEFAULT_ZEROSHOT_PROMPTS[i] for i in sorted(id_to_class)],
    }

    yolo_runs_dir = (smoke_base / "yolo_val_runs").resolve()
    yolo_runs_dir.mkdir(parents=True, exist_ok=True)

    config_results: dict[str, Any] = {}
    for cfg_name, prompts in prompt_configs.items():
        print(f"[TASK-CV-04A] Evaluating '{resolved_weights.name}' with prompt config '{cfg_name}' on {len(val_images)} images...")
        prompt_yaml = _build_prompt_dataset_yaml(
            yaml_path,
            prompts=prompts,
            out_yaml=yolo_runs_dir / f"dataset_{'smoke' if smoke_test else 'full'}_{cfg_name}.yaml",
        )
        model = YOLO(str(resolved_weights))
        if hasattr(model, "set_classes"):
            model.set_classes(prompts)

        t_cfg0 = time.perf_counter()
        fp16_kw = _fp16_ultralytics_kwargs(use_cuda)
        metrics = model.val(
            data=str(prompt_yaml.resolve()),
            split="val",
            imgsz=int(det_cfg["imgsz"]),
            batch=int(batch_size),
            conf=0.001,
            iou=0.6,
            device=resolved_device,
            project=str(yolo_runs_dir),
            name=f"{'smoke' if smoke_test else 'full'}_{cfg_name}",
            exist_ok=True,
            plots=False,
            verbose=False,
            **fp16_kw,
        )
        cfg_sec = round(time.perf_counter() - t_cfg0, 3)

        box_m = metrics.box
        per_class_ap50 = extract_per_class_ap50(
            ap50_values=box_m.ap50,
            ap_class_indices=box_m.ap_class_index,
            id_to_class=id_to_class,
        )
        worst_5 = sorted(
            [{"class_name": k, "ap50": v} for k, v in per_class_ap50.items()],
            key=lambda d: (d["ap50"], d["class_name"]),
        )[:5]

        config_results[cfg_name] = {
            "prompts": prompts,
            "elapsed_sec": cfg_sec,
            "map50": round(float(box_m.map50), 6),
            "map50_95": round(float(box_m.map), 6),
            "precision": round(float(box_m.mp), 6),
            "recall": round(float(box_m.mr), 6),
            "per_class_ap50": per_class_ap50,
            "worst_5_classes_by_ap50": worst_5,
        }
        print(
            f"  -> {cfg_name}: mAP@50={config_results[cfg_name]['map50']:.4f}, "
            f"mAP@50:95={config_results[cfg_name]['map50_95']:.4f}, "
            f"P={config_results[cfg_name]['precision']:.4f}, R={config_results[cfg_name]['recall']:.4f} ({cfg_sec}s)"
        )

        del model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    best_config_name = max(
        config_results.keys(),
        key=lambda k: (config_results[k]["map50"], config_results[k]["map50_95"]),
    )
    best_entry = config_results[best_config_name]

    lat_limit = len(val_images) if smoke_test else min(int(latency_num_images), len(val_images))
    print(f"[TASK-CV-04A] Benchmarking single-image (batch=1) latency for '{best_config_name}' on {lat_limit} images...")
    single_lat = _measure_single_image_latency(
        weights_path=resolved_weights,
        prompts=prompt_configs[best_config_name],
        image_paths=val_images,
        conf_threshold=float(det_cfg["conf_threshold"]),
        iou_threshold=float(det_cfg["iou_threshold"]),
        imgsz=int(det_cfg["imgsz"]),
        device=resolved_device,
        use_cuda=use_cuda,
        limit=lat_limit,
        seed=seed,
        warmup_count=min(10, lat_limit),
    )
    print(
        f"  -> Latency (batch=1): mean={single_lat['mean_ms']} ms, p50={single_lat['p50_ms']} ms, "
        f"p95={single_lat['p95_ms']} ms, FPS={single_lat['fps']}, VRAM={single_lat['peak_vram_mb']} MB"
    )

    gate_cv2 = evaluate_gate_cv2(
        best_map50=best_entry["map50"],
        p95_latency_ms=single_lat["p95_ms"],
    )
    gate_cv2["best_config_name"] = best_config_name
    gate_cv2["worst_5_classes_by_ap50"] = best_entry["worst_5_classes_by_ap50"]
    gate_cv2["status"] = "READY_FOR_LEAD_DECISION"

    report = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "weights": str(resolved_weights).replace("\\", "/"),
        "dataset_yaml": str(yaml_path).replace("\\", "/"),
        "num_val_images": len(val_images),
        "configs": config_results,
        "best_config": {
            "name": best_config_name,
            "map50": best_entry["map50"],
            "map50_95": best_entry["map50_95"],
            "precision": best_entry["precision"],
            "recall": best_entry["recall"],
        },
        "single_image_latency": single_lat,
        "gate_cv2_analysis": gate_cv2,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[TASK-CV-04A] Evaluation report saved to {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Zero-Shot Detector on Fashionpedia 12-class val set.")
    parser.add_argument("--dataset-yaml", type=str, default=None)
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--latency-num-images", type=int, default=200)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    run_detector_zeroshot_eval(
        dataset_yaml=args.dataset_yaml,
        weights_path=args.weights,
        batch_size=args.batch_size,
        latency_num_images=args.latency_num_images,
        smoke_test=args.smoke_test,
        output_override=args.output,
        device=args.device,
    )


if __name__ == "__main__":
    main()
