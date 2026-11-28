"""Export sidecar metadata JSON files for ONNX serving models without re-training.

Generates:
- `models/fashion_attr_metric_head.meta.json` (from `models/fashion_attr_metric_head.pt` + `.onnx`)
- `models/two_tower_user.meta.json` (from `models/two_tower_best.pt` + `.onnx`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.recsys.train_two_tower import AGE_BUCKET_LABELS
from src.utils.config import get_paths_config


def _inspect_onnx_io_names(onnx_path: Path) -> tuple[list[str], list[str]] | None:
    if not onnx_path.exists():
        return None
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        return [i.name for i in sess.get_inputs()], [o.name for o in sess.get_outputs()]
    except Exception:
        return None


def export_attr_metric_head_sidecar(
    pt_path: str | Path = "models/fashion_attr_metric_head.pt",
    onnx_path: str | Path = "models/fashion_attr_metric_head.onnx",
    meta_path: str | Path | None = None,
) -> Path:
    """Write `fashion_attr_metric_head.meta.json` from the trained checkpoint and ONNX graph."""
    pt_p = Path(pt_path)
    onnx_p = Path(onnx_path)
    out_p = Path(meta_path) if meta_path is not None else onnx_p.with_suffix(".meta.json")
    if not pt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {pt_p}")

    ckpt = torch.load(pt_p, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    input_dim = int(cfg.get("input_dim", 768))

    default_outputs = [
        "logits_product_type",
        "logits_colour",
        "logits_pattern",
        "logits_index_group",
        "refined_emb",
    ]
    io_names = _inspect_onnx_io_names(onnx_p)
    in_name = io_names[0][0] if io_names and io_names[0] else "visual_emb"
    out_names = io_names[1] if io_names and io_names[1] else default_outputs

    vocabs_raw = ckpt.get("vocabs", {})
    vocabs = {str(k): [str(v) for v in vals] for k, vals in vocabs_raw.items()}
    train_seen_counts = {str(k): int(v) for k, v in dict(ckpt.get("train_seen_counts", {})).items()}
    selected_weights = {str(k): float(v) for k, v in dict(ckpt.get("selected_rerank_weights", {})).items()}

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "onnx_path": onnx_p.as_posix(),
        "config": cfg,
        "selected_alpha": float(ckpt.get("selected_alpha", 0.7)),
        "selected_rerank_weights": selected_weights,
        "vocabs": vocabs,
        "train_seen_counts": train_seen_counts,
        "onnx_io": {
            "input_name": str(in_name),
            "input_shape": ["B", input_dim],
            "output_names": [str(n) for n in out_names],
        },
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_p


def export_twotower_user_sidecar(
    pt_path: str | Path = "models/two_tower_best.pt",
    onnx_path: str | Path = "models/two_tower_user.onnx",
    meta_path: str | Path | None = None,
) -> Path:
    """Write `two_tower_user.meta.json` from `two_tower_best.pt` and ONNX input/output contract."""
    pt_p = Path(pt_path)
    onnx_p = Path(onnx_path)
    out_p = Path(meta_path) if meta_path is not None else onnx_p.with_suffix(".meta.json")
    if not pt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {pt_p}")

    ckpt = torch.load(pt_p, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    vmaps = dict(ckpt.get("vocab_maps", {}))

    embed_dim = int(cfg.get("embed_dim", 64))
    max_seq_len = int(cfg.get("max_seq_len", 15))
    decay_lambda = float(cfg.get("decay_lambda", 0.03))

    age_map_raw = vmaps.get("age_to_idx") or {lbl: i + 1 for i, lbl in enumerate(AGE_BUCKET_LABELS)}
    age_bucket_to_idx = {str(k): int(v) for k, v in age_map_raw.items()}

    onnx_inputs = [
        {"name": "history_item_vecs", "dtype": "float32", "shape": ["B", max_seq_len, embed_dim]},
        {"name": "history_padding_mask", "dtype": "bool", "shape": ["B", max_seq_len]},
        {"name": "age_bucket_idx", "dtype": "int64", "shape": ["B"]},
        {"name": "history_decay_days", "dtype": "float32", "shape": ["B", max_seq_len]},
    ]
    onnx_outputs = [{"name": "user_emb", "dtype": "float32", "shape": ["B", embed_dim]}]

    io_names = _inspect_onnx_io_names(onnx_p)
    if io_names is not None:
        actual_in, actual_out = io_names
        if len(actual_in) == len(onnx_inputs):
            for spec, actual_name in zip(onnx_inputs, actual_in):
                spec["name"] = str(actual_name)
        if actual_out:
            onnx_outputs[0]["name"] = str(actual_out[0])

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "onnx_path": onnx_p.as_posix(),
        "model_variant": str(ckpt.get("variant_name", cfg.get("mode", "id_meta_visual"))),
        "embed_dim": embed_dim,
        "max_seq_len": max_seq_len,
        "decay_lambda_days": decay_lambda,
        "age_bucket_labels": list(AGE_BUCKET_LABELS),
        "age_bucket_to_idx": age_bucket_to_idx,
        "unk_age_idx": 0,
        "onnx_inputs": onnx_inputs,
        "onnx_outputs": onnx_outputs,
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ONNX sidecar metadata JSONs from checkpoints.")
    parser.add_argument("--attr-pt", type=str, default=None)
    parser.add_argument("--attr-onnx", type=str, default=None)
    parser.add_argument("--tt-pt", type=str, default=None)
    parser.add_argument("--tt-onnx", type=str, default=None)
    args = parser.parse_args()

    paths = get_paths_config()
    m_cfg = paths.get("models", {})

    attr_pt = args.attr_pt or m_cfg.get("attr_metric_head_pt", "models/fashion_attr_metric_head.pt")
    attr_onnx = args.attr_onnx or m_cfg.get("attr_metric_head_onnx", "models/fashion_attr_metric_head.onnx")
    tt_pt = args.tt_pt or m_cfg.get("twotower_best_pt", "models/two_tower_best.pt")
    tt_onnx = args.tt_onnx or m_cfg.get("twotower_user_onnx", "models/two_tower_user.onnx")

    attr_meta = export_attr_metric_head_sidecar(pt_path=attr_pt, onnx_path=attr_onnx)
    tt_meta = export_twotower_user_sidecar(pt_path=tt_pt, onnx_path=tt_onnx)
    print(f"[export_onnx_sidecars] Wrote {attr_meta.as_posix()} and {tt_meta.as_posix()}")


if __name__ == "__main__":
    main()
