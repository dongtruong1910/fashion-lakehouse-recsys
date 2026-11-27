"""ONNX FP16/FP32 Export & Verification utility for fitting models into RTX 4060 8GB VRAM.

See `docs/INFRA_AND_COLAB_GUIDE.md` (Section 2) for the 5-Layer Model Fitting Strategy.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.utils.config import get_class_mapping_config


def _import_torch_for_cuda_dlls() -> Any | None:
    """Import PyTorch first on Windows so CUDA/cuDNN DLLs from torch/lib are on the search path."""
    try:
        import torch

        return torch
    except Exception:
        return None


def _parse_embedded_names(raw_names: str | None) -> dict[int, str]:
    """Parse Ultralytics `names` metadata string stored in ONNX custom_metadata_map."""
    if not raw_names:
        return {}
    try:
        parsed = ast.literal_eval(raw_names)
    except Exception:
        return {}

    if isinstance(parsed, dict):
        return {int(k): str(v) for k, v in parsed.items()}
    if isinstance(parsed, (list, tuple)):
        return {int(i): str(v) for i, v in enumerate(parsed)}
    return {}


def can_run_onnx_cuda_fp16(
    imgsz: int = 320,
) -> tuple[bool, str]:
    """Probe whether onnxruntime CUDAExecutionProvider can actually initialize on this machine."""
    torch = _import_torch_for_cuda_dlls()
    if torch is None or not torch.cuda.is_available():
        return False, "PyTorch CUDA is unavailable."
    try:
        import onnx
        from onnx import TensorProto, helper
        import onnxruntime as ort
    except ImportError as exc:
        return False, f"onnx/onnxruntime not installed: {exc}"

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available:
        return False, f"CUDAExecutionProvider not in available providers {available}."

    # Actually probe CUDA provider DLL loading via a tiny 1-op Identity graph
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 1])
    node = helper.make_node("Identity", inputs=["x"], outputs=["y"])
    graph = helper.make_graph([node], "probe", [x], [y])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    try:
        sess = ort.InferenceSession(
            model.SerializeToString(),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        active = sess.get_providers()
        if "CUDAExecutionProvider" in active:
            return True, "CUDAExecutionProvider initialized successfully."
        return False, f"CUDAExecutionProvider failed DLL init and fell back to {active}."
    except Exception as exc:
        return False, f"CUDAExecutionProvider probe error: {exc}"


def export_yolo_to_onnx(
    pt_weights_path: str | Path,
    imgsz: int = 640,
    half: bool = True,
    output_path: str | Path | None = None,
    device: str | None = None,
    opset: int = 17,
    simplify: bool = True,
) -> Path:
    """Export trained Ultralytics YOLO11 weights (.pt) to ONNX Runtime format (FP16 by default)."""
    torch = _import_torch_for_cuda_dlls()
    from ultralytics import YOLO

    weights_path = Path(pt_weights_path)
    if not weights_path.exists():
        raise FileNotFoundError(f"YOLO weights file not found: '{weights_path}'.")

    cuda_available = bool(torch is not None and torch.cuda.is_available())
    if device is None:
        resolved_device = "0" if cuda_available else "cpu"
    else:
        resolved_device = str(device)

    is_cpu = resolved_device.lower() == "cpu" or not cuda_available
    effective_half = bool(half)
    if effective_half and is_cpu:
        print(
            "[export_onnx] WARNING: half=True requires CUDA GPU, but running on CPU. "
            "Falling back to FP32 (half=False).",
            file=sys.stderr,
        )
        effective_half = False

    model = YOLO(str(weights_path))
    exported_raw = model.export(
        format="onnx",
        imgsz=int(imgsz),
        half=effective_half,
        simplify=bool(simplify),
        opset=int(opset),
        device=resolved_device,
    )
    exported_path = Path(str(exported_raw))
    if not exported_path.exists():
        raise RuntimeError(f"Ultralytics export did not produce expected file: '{exported_path}'.")

    if output_path is not None:
        target_path = Path(output_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if exported_path.resolve() != target_path.resolve():
            shutil.move(str(exported_path), str(target_path))
            exported_path = target_path

    return exported_path


def verify_onnx_detector(
    onnx_path: str | Path,
    sample_image_path: str | Path | None = None,
    expected_classes: int = 12,
    prefer_cuda: bool = True,
) -> dict[str, Any]:
    """Validate ONNX graph, embedded 12-class ontology metadata, providers, and forward pass."""
    model_path = Path(onnx_path)
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: '{model_path}'.")

    # Always import torch first on Windows so CUDA/cuDNN DLLs are loaded before onnxruntime.
    torch = _import_torch_for_cuda_dlls()
    cuda_available = bool(torch is not None and torch.cuda.is_available())

    onnx_checker_passed: bool | None = None
    try:
        import onnx

        onnx_model = onnx.load(str(model_path))
        onnx.checker.check_model(onnx_model)
        onnx_checker_passed = True
    except ImportError:
        onnx_checker_passed = None

    import onnxruntime as ort

    available_providers = list(ort.get_available_providers())
    providers: list[str] = []
    if prefer_cuda and cuda_available and "CUDAExecutionProvider" in available_providers:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")

    session_error: str | None = None
    session: Any = None
    try:
        session = ort.InferenceSession(str(model_path), providers=providers)
    except Exception as exc:
        session_error = str(exc)
        if providers != ["CPUExecutionProvider"]:
            print(
                f"[verify_onnx] WARNING: Failed to open InferenceSession with {providers} ({exc}). "
                "Trying CPUExecutionProvider...",
                file=sys.stderr,
            )
            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    active_providers = list(session.get_providers())
    primary_provider = active_providers[0] if active_providers else "unknown"

    inp = session.get_inputs()[0]
    input_name = str(inp.name)
    input_type = str(inp.type)
    input_shape = [int(d) if isinstance(d, int) else d for d in inp.shape]
    static_batch_size = input_shape[0] if len(input_shape) >= 1 and isinstance(input_shape[0], int) else None

    is_fp16_model = "float16" in input_type.lower()
    input_dtype = "float16" if is_fp16_model else "float32"
    np_dtype = np.float16 if is_fp16_model else np.float32

    if is_fp16_model and primary_provider != "CUDAExecutionProvider":
        print(
            "[verify_onnx] WARNING: FP16 ONNX model is running on CPUExecutionProvider "
            "(not CUDAExecutionProvider). On Windows, check CUDA/cuDNN DLLs or export FP32 for CPU.",
            file=sys.stderr,
        )

    h = int(input_shape[2]) if len(input_shape) >= 4 and isinstance(input_shape[2], int) else 640
    w = int(input_shape[3]) if len(input_shape) >= 4 and isinstance(input_shape[3], int) else 640
    bs = int(static_batch_size) if static_batch_size is not None else 1

    if sample_image_path is not None:
        with Image.open(sample_image_path) as im:
            resized = im.convert("RGB").resize((w, h), Image.BILINEAR)
            chw = np.transpose(np.asarray(resized, dtype=np.float32) / 255.0, (2, 0, 1))
        sample_arr = np.repeat(chw[None, ...], bs, axis=0).astype(np_dtype)
    else:
        rng = np.random.default_rng(42)
        sample_arr = rng.random((bs, 3, h, w), dtype=np.float32).astype(np_dtype)

    forward_pass_ok = False
    has_nan_or_inf = False
    output_shapes: list[list[int]] = []
    forward_error: str | None = None
    try:
        outputs = session.run(None, {input_name: sample_arr})
        output_shapes = [list(np.asarray(out).shape) for out in outputs]
        has_nan_or_inf = any(not bool(np.isfinite(np.asarray(out)).all()) for out in outputs)
        forward_pass_ok = not has_nan_or_inf and len(outputs) > 0
    except Exception as exc:
        forward_error = str(exc)

    meta = session.get_modelmeta().custom_metadata_map or {}
    embedded_names = _parse_embedded_names(meta.get("names"))
    class_cfg = get_class_mapping_config()
    canonical_12 = {int(k): str(v) for k, v in class_cfg["detector_classes"].items()}
    names_valid_fashion12 = (
        len(embedded_names) == int(expected_classes)
        and embedded_names == canonical_12
        and embedded_names.get(0, "").strip().lower() != "person"
    )

    size_mb = round(model_path.stat().st_size / (1024.0 * 1024.0), 3)
    return {
        "onnx_path": str(model_path).replace("\\", "/"),
        "model_size_mb": size_mb,
        "onnx_checker_passed": onnx_checker_passed,
        "available_providers": available_providers,
        "active_providers": active_providers,
        "primary_provider": primary_provider,
        "session_fallback_error": session_error,
        "input_name": input_name,
        "input_type": input_type,
        "input_dtype": input_dtype,
        "input_shape": input_shape,
        "static_batch_size": static_batch_size,
        "output_shapes": output_shapes,
        "forward_pass_ok": forward_pass_ok,
        "has_nan_or_inf": has_nan_or_inf,
        "forward_error": forward_error,
        "num_classes": len(embedded_names),
        "embedded_names": embedded_names,
        "names_valid_fashion12": names_valid_fashion12,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO11 .pt weights to ONNX and verify.")
    parser.add_argument("--weights", type=str, default=None, help="Path to source .pt weights.")
    parser.add_argument("--output", type=str, default=None, help="Target .onnx file path.")
    parser.add_argument("--imgsz", type=int, default=640, help="Square image size for export.")
    parser.add_argument("--half", dest="half", action="store_true", default=True, help="Export FP16 ONNX.")
    parser.add_argument("--no-half", dest="half", action="store_false", help="Export FP32 ONNX.")
    parser.add_argument("--device", type=str, default=None, help="Export device ('0', 'cpu', ...).")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument("--sample-image", type=str, default=None, help="Optional sample image for verification.")
    parser.add_argument("--verify-only", type=str, default=None, help="Verify an existing .onnx file without exporting.")
    args = parser.parse_args()

    if args.verify_only:
        report = verify_onnx_detector(args.verify_only, sample_image_path=args.sample_image)
    else:
        if not args.weights:
            parser.error("--weights is required unless --verify-only is specified.")
        onnx_out = export_yolo_to_onnx(
            pt_weights_path=args.weights,
            imgsz=args.imgsz,
            half=args.half,
            output_path=args.output,
            device=args.device,
            opset=args.opset,
        )
        report = verify_onnx_detector(onnx_out, sample_image_path=args.sample_image)

    import json

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["forward_pass_ok"]:
        raise RuntimeError(f"ONNX verification forward pass failed: {report.get('forward_error')}")
    if not report["names_valid_fashion12"]:
        raise RuntimeError(
            f"ONNX embedded `names` did not match 12 canonical fashion classes: {report['embedded_names']}"
        )


if __name__ == "__main__":
    main()
