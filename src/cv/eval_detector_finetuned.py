"""TASK-CV-04B: Evaluate Fine-tuned YOLO11 Detector (.pt & .onnx) and compare against Zero-Shot Baseline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.cv.eval_detector_zeroshot import (
    _collect_val_images,
    _fp16_ultralytics_kwargs,
    extract_per_class_ap50,
)
from src.cv.export_onnx import export_yolo_to_onnx, verify_onnx_detector
from src.utils.config import get_class_mapping_config, get_model_config, get_paths_config
from src.utils.seed import seed_everything

DEFAULT_CONF_SWEEP_THRESHOLDS: tuple[float, ...] = (0.15, 0.20, 0.25, 0.28, 0.35, 0.45)


def resolve_finetuned_eval_output_path(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
) -> Path:
    """Resolve isolated smoke output vs production detector comparison path (Finding A03)."""
    prod_out = Path(paths["reports"]["tables_dir"]) / "detector_comparison.json"
    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    smoke_out = smoke_base / "reports" / "detector_comparison_smoke.json"

    if not smoke_test:
        return Path(output_override) if output_override else prod_out

    out_path = Path(output_override) if output_override else smoke_out
    if out_path.resolve() == prod_out.resolve():
        raise ValueError(
            f"Safety violation (A03): smoke run cannot overwrite production report '{prod_out}'."
        )
    return out_path


def _extract_zeroshot_latency_for_config(
    zeroshot_report: dict[str, Any],
    cfg_name: str,
) -> dict[str, Any]:
    best_name = str(zeroshot_report.get("best_config", {}).get("name", ""))
    if cfg_name == best_name:
        return dict(zeroshot_report.get("single_image_latency", {}))
    return {}


def build_detector_comparison_summary(
    zeroshot_report: dict[str, Any],
    finetuned_pt_eval: dict[str, Any],
    finetuned_onnx_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build 4-config detector comparison table and 12-class AP@50 delta breakdown."""
    zs_configs = zeroshot_report.get("configs", {})
    if not zs_configs:
        raise ValueError("zeroshot_report must contain non-empty 'configs' mapping.")

    best_zs_name = max(
        zs_configs.keys(),
        key=lambda k: (float(zs_configs[k]["map50"]), float(zs_configs[k]["map50_95"])),
    )
    best_zs = zs_configs[best_zs_name]
    best_zs_map50 = float(best_zs["map50"])
    best_zs_map50_95 = float(best_zs["map50_95"])
    best_zs_per_class = {str(k): float(v) for k, v in best_zs.get("per_class_ap50", {}).items()}

    pt_map50 = float(finetuned_pt_eval["map50"])
    pt_map50_95 = float(finetuned_pt_eval["map50_95"])
    pt_lat = finetuned_pt_eval.get("single_image_latency", {})
    pt_per_class = {str(k): float(v) for k, v in finetuned_pt_eval.get("per_class_ap50", {}).items()}

    delta_map50 = round(pt_map50 - best_zs_map50, 6)
    delta_map50_95 = round(pt_map50_95 - best_zs_map50_95, 6)

    models_table: dict[str, Any] = {}
    for cfg_key, target_key in (
        ("canonical_12", "zeroshot_canonical_12"),
        ("descriptive_12", "zeroshot_descriptive_12"),
    ):
        if cfg_key in zs_configs:
            entry = zs_configs[cfg_key]
            lat = _extract_zeroshot_latency_for_config(zeroshot_report, cfg_key)
            models_table[target_key] = {
                "map50": round(float(entry["map50"]), 6),
                "map50_95": round(float(entry["map50_95"]), 6),
                "precision": round(float(entry["precision"]), 6),
                "recall": round(float(entry["recall"]), 6),
                "p50_ms": lat.get("p50_ms"),
                "p95_ms": lat.get("p95_ms"),
                "fps": lat.get("fps"),
                "peak_vram_mb": lat.get("peak_vram_mb"),
                "model_size_mb": None,
            }

    models_table["yolo11m_finetuned_pt"] = {
        "map50": round(pt_map50, 6),
        "map50_95": round(pt_map50_95, 6),
        "precision": round(float(finetuned_pt_eval["precision"]), 6),
        "recall": round(float(finetuned_pt_eval["recall"]), 6),
        "p50_ms": pt_lat.get("p50_ms"),
        "p95_ms": pt_lat.get("p95_ms"),
        "fps": pt_lat.get("fps"),
        "peak_vram_mb": pt_lat.get("peak_vram_mb"),
        "model_size_mb": finetuned_pt_eval.get("model_size_mb"),
        "delta_vs_best_zeroshot_map50": delta_map50,
        "delta_vs_best_zeroshot_map50_95": delta_map50_95,
    }

    onnx_per_class: dict[str, float] = {}
    if finetuned_onnx_eval is not None:
        onnx_map50 = float(finetuned_onnx_eval["map50"])
        onnx_map50_95 = float(finetuned_onnx_eval["map50_95"])
        onnx_lat = finetuned_onnx_eval.get("single_image_latency", {})
        onnx_per_class = {
            str(k): float(v) for k, v in finetuned_onnx_eval.get("per_class_ap50", {}).items()
        }
        onnx_dtype = str(finetuned_onnx_eval.get("dtype", "float16"))
        onnx_table_key = (
            "yolo11m_finetuned_onnx_fp16" if onnx_dtype == "float16" else "yolo11m_finetuned_onnx_fp32"
        )
        models_table[onnx_table_key] = {
            "map50": round(onnx_map50, 6),
            "map50_95": round(onnx_map50_95, 6),
            "precision": round(float(finetuned_onnx_eval["precision"]), 6),
            "recall": round(float(finetuned_onnx_eval["recall"]), 6),
            "p50_ms": onnx_lat.get("p50_ms"),
            "p95_ms": onnx_lat.get("p95_ms"),
            "fps": onnx_lat.get("fps"),
            "peak_vram_mb": onnx_lat.get("peak_vram_mb"),
            "model_size_mb": finetuned_onnx_eval.get("model_size_mb"),
            "dtype": onnx_dtype,
            "provider": finetuned_onnx_eval.get("provider"),
            "delta_vs_pt_map50": round(onnx_map50 - pt_map50, 6),
            "delta_vs_pt_map50_95": round(onnx_map50_95 - pt_map50_95, 6),
        }

    all_classes = sorted(set(best_zs_per_class.keys()) | set(pt_per_class.keys()))
    per_class_delta_ap50: dict[str, float] = {}
    per_class_details: list[dict[str, Any]] = []
    for cls_name in all_classes:
        zs_ap = round(best_zs_per_class.get(cls_name, 0.0), 6)
        ft_ap = round(pt_per_class.get(cls_name, 0.0), 6)
        delta_ap = round(ft_ap - zs_ap, 6)
        per_class_delta_ap50[cls_name] = delta_ap
        detail: dict[str, Any] = {
            "class_name": cls_name,
            "zeroshot_ap50": zs_ap,
            "finetuned_pt_ap50": ft_ap,
            "delta_ap50": delta_ap,
        }
        if onnx_per_class:
            detail["finetuned_onnx_ap50"] = round(onnx_per_class.get(cls_name, 0.0), 6)
        per_class_details.append(detail)

    top_improved_classes = sorted(
        per_class_details,
        key=lambda d: (-float(d["delta_ap50"]), d["class_name"]),
    )

    gate_source = finetuned_onnx_eval if finetuned_onnx_eval is not None else finetuned_pt_eval
    p95_for_gate = gate_source.get("single_image_latency", {}).get("p95_ms")
    map50_for_gate = float(gate_source["map50"])
    gate_provider = gate_source.get("provider")
    gate_dtype = gate_source.get("dtype")
    gate_acceptance = {
        "map50_threshold": 0.50,
        "p95_latency_threshold_ms": 30.0,
        "achieved_map50": round(map50_for_gate, 6),
        "achieved_p95_ms": p95_for_gate,
        "provider": gate_provider,
        "dtype": gate_dtype,
        "passed": bool(
            map50_for_gate >= 0.50 and (p95_for_gate is not None and float(p95_for_gate) < 30.0)
        ),
    }

    return {
        "best_zeroshot_config": best_zs_name,
        "best_zeroshot_map50": round(best_zs_map50, 6),
        "best_zeroshot_map50_95": round(best_zs_map50_95, 6),
        "finetuned_pt_map50": round(pt_map50, 6),
        "finetuned_pt_map50_95": round(pt_map50_95, 6),
        "delta_map50": delta_map50,
        "delta_map50_95": delta_map50_95,
        "models": models_table,
        "per_class_delta_ap50": per_class_delta_ap50,
        "top_improved_classes": top_improved_classes,
        "gate_cv2_acceptance": gate_acceptance,
    }


def compute_conf_sweep_from_scores(
    image_conf_lists: Sequence[Sequence[float]],
    thresholds: Sequence[float] = DEFAULT_CONF_SWEEP_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Compute detection count and zero-detection ratio across confidence thresholds from one pass."""
    n_images = len(image_conf_lists)
    if n_images == 0:
        return []
    results: list[dict[str, Any]] = []
    for thr in sorted(float(t) for t in thresholds):
        counts = [sum(1 for c in scores if float(c) >= thr) for scores in image_conf_lists]
        zero_cnt = sum(1 for c in counts if c == 0)
        results.append(
            {
                "conf_threshold": round(thr, 4),
                "avg_detections_per_image": round(float(np.mean(counts)), 3),
                "zero_detection_image_ratio": round(zero_cnt / float(n_images), 4),
            }
        )
    return results


def _copy_eval_plots(run_dir: Path, save_plots_dir: Path) -> list[str]:
    save_plots_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for pattern in ("*.png", "*.jpg"):
        for src in sorted(run_dir.glob(pattern)):
            dst = save_plots_dir / src.name
            shutil.copy2(src, dst)
            copied.append(str(dst).replace("\\", "/"))
    return copied


def _evaluate_single_checkpoint(
    weights_path: Path,
    yaml_path: Path,
    val_images: list[Path],
    id_to_class: dict[int, str],
    imgsz: int,
    batch_size: int,
    conf_latency: float,
    iou_latency: float,
    latency_num_images: int,
    seed: int,
    smoke_test: bool,
    yolo_runs_dir: Path,
    run_tag: str,
    save_plots_dir: Path | None = None,
    conf_sweep_thresholds: Sequence[float] = DEFAULT_CONF_SWEEP_THRESHOLDS,
    precomputed_onnx_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    is_onnx = weights_path.suffix.lower() == ".onnx"
    use_cuda = torch.cuda.is_available()
    onnx_info: dict[str, Any] | None = None
    effective_dtype = "float16" if use_cuda else "float32"
    provider_label = f"PyTorch ({'CUDA' if use_cuda else 'CPU'})"
    eval_device = "0" if use_cuda else "cpu"
    val_batch = int(batch_size)
    val_rect = True
    fp16_kw = _fp16_ultralytics_kwargs(use_cuda)

    if is_onnx:
        onnx_info = precomputed_onnx_info if precomputed_onnx_info is not None else verify_onnx_detector(weights_path)
        if not onnx_info["forward_pass_ok"]:
            raise RuntimeError(
                f"ONNX verification failed for '{weights_path}': {onnx_info.get('forward_error')}"
            )
        if not onnx_info["names_valid_fashion12"]:
            raise RuntimeError(
                f"ONNX embedded names invalid for 12 fashion classes: {onnx_info.get('embedded_names')}"
            )
        effective_dtype = str(onnx_info["input_dtype"])
        provider_label = str(onnx_info["primary_provider"])
        # Static-shape ONNX (e.g. batch=1, 640x640) crashes Ultralytics model.val() with rect=True/batch>1.
        val_batch = 1
        val_rect = False
        onnx_on_cuda = provider_label == "CUDAExecutionProvider"
        eval_device = "0" if onnx_on_cuda else "cpu"
        fp16_kw = _fp16_ultralytics_kwargs(effective_dtype == "float16" and onnx_on_cuda)

    model = YOLO(str(weights_path), task="detect")
    run_name = f"{'smoke' if smoke_test else 'full'}_{run_tag}"
    do_plots = bool(save_plots_dir is not None and not smoke_test)

    t0 = time.perf_counter()
    metrics = model.val(
        data=str(yaml_path.resolve()),
        split="val",
        imgsz=int(imgsz),
        batch=val_batch,
        rect=val_rect,
        conf=0.001,
        iou=0.6,
        device=eval_device,
        project=str(yolo_runs_dir),
        name=run_name,
        exist_ok=True,
        plots=do_plots,
        verbose=False,
        **fp16_kw,
    )
    val_elapsed = round(time.perf_counter() - t0, 3)

    box_m = metrics.box
    per_class_ap50 = extract_per_class_ap50(
        ap50_values=box_m.ap50,
        ap_class_indices=box_m.ap_class_index,
        id_to_class=id_to_class,
    )
    copied_plots: list[str] = []
    if do_plots and save_plots_dir is not None:
        copied_plots = _copy_eval_plots(yolo_runs_dir / run_name, save_plots_dir / run_tag)

    # Single-image latency (batch=1) on deterministic subset
    rng = np.random.default_rng(seed)
    n_sample = len(val_images) if smoke_test else min(int(latency_num_images), len(val_images))
    chosen_idx = sorted(rng.choice(len(val_images), size=n_sample, replace=False).tolist())
    pil_images: list[Image.Image] = []
    for idx in chosen_idx:
        with Image.open(val_images[idx]) as im:
            pil_images.append(im.convert("RGB"))

    n_warmup = min(10, len(pil_images))
    for im in pil_images[:n_warmup]:
        model.predict(
            source=im,
            imgsz=int(imgsz),
            conf=conf_latency,
            iou=iou_latency,
            device=eval_device,
            verbose=False,
            **fp16_kw,
        )

    track_cuda = (not is_onnx and use_cuda) or (is_onnx and eval_device != "cpu" and use_cuda)
    if track_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    det_counts: list[int] = []
    zero_det = 0
    for im in pil_images:
        if track_cuda:
            torch.cuda.synchronize()
        t_p0 = time.perf_counter()
        res = model.predict(
            source=im,
            imgsz=int(imgsz),
            conf=conf_latency,
            iou=iou_latency,
            device=eval_device,
            verbose=False,
            **fp16_kw,
        )
        if track_cuda:
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t_p0) * 1000.0)
        n_det = len(res[0].boxes) if res and res[0].boxes is not None else 0
        det_counts.append(n_det)
        if n_det == 0:
            zero_det += 1

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if track_cuda else 0.0
    )

    # Single-pass confidence threshold sweep at min(thresholds)
    min_conf = min(float(t) for t in conf_sweep_thresholds)
    sweep_scores: list[list[float]] = []
    for im in pil_images:
        res_s = model.predict(
            source=im,
            imgsz=int(imgsz),
            conf=min_conf,
            iou=iou_latency,
            device=eval_device,
            verbose=False,
            **fp16_kw,
        )
        if res_s and res_s[0].boxes is not None and len(res_s[0].boxes) > 0:
            sweep_scores.append([float(v) for v in res_s[0].boxes.conf.tolist()])
        else:
            sweep_scores.append([])
    conf_sweep = compute_conf_sweep_from_scores(sweep_scores, thresholds=conf_sweep_thresholds)

    device_name = torch.cuda.get_device_name(0) if eval_device != "cpu" and use_cuda else "CPU"
    del model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "weights_path": str(weights_path).replace("\\", "/"),
        "format": "onnx" if is_onnx else "pytorch",
        "eval_imgsz": int(imgsz),
        "dtype": effective_dtype,
        "provider": provider_label,
        "model_size_mb": round(weights_path.stat().st_size / (1024.0 * 1024.0), 3),
        "val_elapsed_sec": val_elapsed,
        "map50": round(float(box_m.map50), 6),
        "map50_95": round(float(box_m.map), 6),
        "precision": round(float(box_m.mp), 6),
        "recall": round(float(box_m.mr), 6),
        "per_class_ap50": per_class_ap50,
        "single_image_latency": {
            "num_images": len(pil_images),
            "warmup_images": n_warmup,
            "batch_size": 1,
            "conf_threshold": conf_latency,
            "iou_threshold": iou_latency,
            "mean_ms": round(mean_ms, 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "fps": round(1000.0 / max(1e-6, mean_ms), 2),
            "avg_detections_per_image": round(float(np.mean(det_counts)), 3),
            "zero_detection_image_ratio": round(zero_det / float(len(pil_images)), 4),
            "peak_vram_mb": peak_vram_mb,
            "device_name": device_name,
            "dtype": effective_dtype,
            "provider": provider_label,
        },
        "confidence_sweep": conf_sweep,
        "onnx_verification": onnx_info,
        "saved_plots": copied_plots,
    }


def run_finetuned_detector_eval(
    weights_path: str,
    onnx_weights_path: str | None = None,
    dataset_yaml: str | None = None,
    zeroshot_report_path: str | None = None,
    batch_size: int = 16,
    latency_num_images: int = 200,
    imgsz: int | None = None,
    save_plots_dir: str | None = None,
    smoke_test: bool = False,
    output_override: str | None = None,
) -> dict[str, Any]:
    """Run full/smoke evaluation on fine-tuned YOLO11 checkpoint(s) and compare against Zero-Shot."""
    t_start = time.perf_counter()
    paths = get_paths_config()
    model_cfg = get_model_config()
    class_cfg = get_class_mapping_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    det_cfg = model_cfg["cv"]["detector"]
    id_to_class = {int(k): str(v) for k, v in class_cfg["detector_classes"].items()}
    eval_imgsz = int(imgsz or det_cfg["imgsz"])
    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))

    if dataset_yaml:
        yaml_path = Path(dataset_yaml)
    elif smoke_test:
        yaml_path = smoke_base / "fashionpedia_yolo_smoke" / "dataset.yaml"
    else:
        yaml_path = (
            Path(paths["splits"]["hm_product_split"]).parent / "fashionpedia_yolo_val" / "dataset.yaml"
        )
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: '{yaml_path}'.")

    zs_path = Path(zeroshot_report_path or (Path(paths["reports"]["tables_dir"]) / "detector_zeroshot_eval.json"))
    if not zs_path.exists():
        raise FileNotFoundError(f"Zero-shot report not found: '{zs_path}'.")
    zeroshot_report = json.loads(zs_path.read_text(encoding="utf-8"))

    out_path = resolve_finetuned_eval_output_path(
        paths, smoke_test=smoke_test, output_override=output_override
    )
    val_images = _collect_val_images(yaml_path)
    if not val_images:
        raise RuntimeError(f"No validation images found via '{yaml_path}'.")

    yolo_runs_dir = (smoke_base / "yolo_val_runs").resolve()
    yolo_runs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = Path(save_plots_dir) if save_plots_dir else None

    primary_path = Path(weights_path)
    if not primary_path.exists():
        raise FileNotFoundError(f"Primary weights not found: '{primary_path}'.")

    # Pre-verify ONNX (if provided) so both .pt and .onnx share the exact same eval resolution when --imgsz is omitted
    pre_onnx_path: Path | None = None
    pre_onnx_info: dict[str, Any] | None = None
    fp16_cpu_fallback_applied = False
    if onnx_weights_path:
        pre_onnx_path = Path(onnx_weights_path)
        if not pre_onnx_path.exists():
            raise FileNotFoundError(f"ONNX weights not found: '{pre_onnx_path}'.")
        pre_onnx_info = verify_onnx_detector(pre_onnx_path)
        if (
            smoke_test
            and pre_onnx_info["input_dtype"] == "float16"
            and pre_onnx_info["primary_provider"] != "CUDAExecutionProvider"
            and primary_path.suffix.lower() == ".pt"
        ):
            fallback_imgsz = (
                int(pre_onnx_info["input_shape"][2])
                if len(pre_onnx_info["input_shape"]) >= 4 and isinstance(pre_onnx_info["input_shape"][2], int)
                else eval_imgsz
            )
            fallback_onnx_p = pre_onnx_path.with_name(f"{pre_onnx_path.stem}_cpu_fp32.onnx")
            print(
                f"[TASK-CV-04B] CUDAExecutionProvider unavailable locally ({pre_onnx_info['primary_provider']}); "
                f"falling back smoke ONNX eval to FP32 at '{fallback_onnx_p.name}'."
            )
            pre_onnx_path = export_yolo_to_onnx(
                pt_weights_path=primary_path,
                imgsz=fallback_imgsz,
                half=False,
                output_path=fallback_onnx_p,
                device="cpu",
            )
            pre_onnx_info = verify_onnx_detector(pre_onnx_path, prefer_cuda=False)
            fp16_cpu_fallback_applied = True

    primary_imgsz = eval_imgsz
    primary_pre_onnx_info: dict[str, Any] | None = None
    if primary_path.suffix.lower() == ".onnx" and imgsz is None:
        primary_pre_onnx_info = verify_onnx_detector(primary_path)
        if len(primary_pre_onnx_info["input_shape"]) >= 4 and isinstance(primary_pre_onnx_info["input_shape"][2], int):
            primary_imgsz = int(primary_pre_onnx_info["input_shape"][2])
    elif (
        imgsz is None
        and pre_onnx_info is not None
        and len(pre_onnx_info["input_shape"]) >= 4
        and isinstance(pre_onnx_info["input_shape"][2], int)
    ):
        # Ensure .pt and static .onnx are evaluated at identical resolution for fair parity comparison
        primary_imgsz = int(pre_onnx_info["input_shape"][2])

    print(
        f"[TASK-CV-04B] Evaluating primary weights '{primary_path.name}' "
        f"(imgsz={primary_imgsz}) on {len(val_images)} images..."
    )
    primary_eval = _evaluate_single_checkpoint(
        weights_path=primary_path,
        yaml_path=yaml_path,
        val_images=val_images,
        id_to_class=id_to_class,
        imgsz=primary_imgsz,
        batch_size=batch_size,
        conf_latency=float(det_cfg["conf_threshold"]),
        iou_latency=float(det_cfg["iou_threshold"]),
        latency_num_images=latency_num_images,
        seed=seed,
        smoke_test=smoke_test,
        yolo_runs_dir=yolo_runs_dir,
        run_tag="finetuned_primary",
        save_plots_dir=plots_dir,
        precomputed_onnx_info=primary_pre_onnx_info,
    )

    onnx_eval: dict[str, Any] | None = None
    if pre_onnx_path is not None and pre_onnx_info is not None:
        onnx_imgsz = eval_imgsz
        if imgsz is None and len(pre_onnx_info["input_shape"]) >= 4 and isinstance(pre_onnx_info["input_shape"][2], int):
            onnx_imgsz = int(pre_onnx_info["input_shape"][2])
        print(
            f"[TASK-CV-04B] Evaluating ONNX weights '{pre_onnx_path.name}' "
            f"(imgsz={onnx_imgsz}, batch=1, rect=False)..."
        )
        onnx_eval = _evaluate_single_checkpoint(
            weights_path=pre_onnx_path,
            yaml_path=yaml_path,
            val_images=val_images,
            id_to_class=id_to_class,
            imgsz=onnx_imgsz,
            batch_size=1,
            conf_latency=float(det_cfg["conf_threshold"]),
            iou_latency=float(det_cfg["iou_threshold"]),
            latency_num_images=latency_num_images,
            seed=seed,
            smoke_test=smoke_test,
            yolo_runs_dir=yolo_runs_dir,
            run_tag="finetuned_onnx",
            save_plots_dir=plots_dir,
            precomputed_onnx_info=pre_onnx_info,
        )
        onnx_eval["fp16_cpu_fallback_applied"] = fp16_cpu_fallback_applied

    comparison = build_detector_comparison_summary(
        zeroshot_report=zeroshot_report,
        finetuned_pt_eval=primary_eval,
        finetuned_onnx_eval=onnx_eval,
    )

    report = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "dataset_yaml": str(yaml_path).replace("\\", "/"),
        "zeroshot_report": str(zs_path).replace("\\", "/"),
        "num_val_images": len(val_images),
        "finetuned_pt_eval": primary_eval,
        "finetuned_onnx_eval": onnx_eval,
        "comparison_summary": comparison,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[TASK-CV-04B] Detector comparison report saved to {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned YOLO11 detector vs Zero-Shot.")
    parser.add_argument("--weights", type=str, required=True, help="Path to .pt or .onnx weights.")
    parser.add_argument("--onnx-weights", type=str, default=None, help="Optional .onnx weights for parity eval.")
    parser.add_argument("--dataset-yaml", type=str, default=None)
    parser.add_argument("--zeroshot-report", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--latency-num-images", type=int, default=200)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--save-plots-dir", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    run_finetuned_detector_eval(
        weights_path=args.weights,
        onnx_weights_path=args.onnx_weights,
        dataset_yaml=args.dataset_yaml,
        zeroshot_report_path=args.zeroshot_report,
        batch_size=args.batch_size,
        latency_num_images=args.latency_num_images,
        imgsz=args.imgsz,
        save_plots_dir=args.save_plots_dir,
        smoke_test=args.smoke_test,
        output_override=args.output,
    )


if __name__ == "__main__":
    main()
