"""Stage 2.5 & 3.5 CV: Multi-Task Fashion Attribute & Metric Learning Head + Hierarchical Visual Re-ranker.

Operates on frozen 768-d L2-normalized embeddings from `Marqo/marqo-fashionSigLIP`:
1. Predicts 4 fine-grained fashion attributes (`product_type`, `colour`, `pattern`, `index_group`).
2. Produces a convexly-blended Residual Metric Embedding `v_refined(alpha)` trained with SupCon Loss.
3. Provides Stage 3.5 pure-NumPy Hierarchical Visual Re-ranking (`rerank_visual_candidates`) for Top-50 Qdrant hits.
4. Exports CPU FP32 ONNX (`opset=17`) and verifies PyTorch <-> ONNX Runtime parity (< 1e-4 max abs diff).
"""

from __future__ import annotations

from collections import defaultdict
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler

from src.contracts.schemas import AttributePrediction, PredictedAttributes


class ResidualMLPBlock(nn.Module):
    """Pre-Norm Residual MLP block in embedding space."""

    def __init__(self, hidden_dim: int = 512, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.fc2(self.drop(self.act(self.fc1(self.norm(h)))))


class MultiTaskFashionAttrMetricHead(nn.Module):
    """Frozen-Backbone Pre-Norm Residual MLP Adapter (~1.7M params) for 4 Attributes + Metric Learning."""

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 512,
        num_product_types: int = 131,
        num_colours: int = 50,
        num_patterns: int = 30,
        num_index_groups: int = 5,
        dropout: float = 0.15,
        input_noise_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.input_noise_std = float(input_noise_std)

        self.input_proj = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [
                ResidualMLPBlock(self.hidden_dim, dropout=dropout),
                ResidualMLPBlock(self.hidden_dim, dropout=dropout),
            ]
        )
        self.trunk_norm = nn.LayerNorm(self.hidden_dim)

        self.head_product_type = nn.Linear(self.hidden_dim, int(num_product_types))
        self.head_colour = nn.Linear(self.hidden_dim, int(num_colours))
        self.head_pattern = nn.Linear(self.hidden_dim, int(num_patterns))
        self.head_index_group = nn.Linear(self.hidden_dim, int(num_index_groups))

        self.metric_proj = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.input_dim),
        )
        nn.init.normal_(self.metric_proj[-1].weight, std=1e-3)
        nn.init.zeros_(self.metric_proj[-1].bias)

    def forward(self, x: torch.Tensor, alpha: float = 0.3) -> dict[str, torch.Tensor]:
        x_norm = F.normalize(x, p=2, dim=-1)
        if self.training and self.input_noise_std > 0.0:
            noise = torch.randn_like(x_norm) * self.input_noise_std
            x_in = F.normalize(x_norm + noise, p=2, dim=-1)
        else:
            x_in = x_norm

        h = self.input_proj(x_in)
        for block in self.blocks:
            h = block(h)
        h = self.trunk_norm(h)

        metric_delta = self.metric_proj(h)
        adapted = F.normalize(x_norm + metric_delta, p=2, dim=-1)
        alpha_f = float(alpha)
        refined_emb = F.normalize((1.0 - alpha_f) * x_norm + alpha_f * adapted, p=2, dim=-1)

        return {
            "logits_product_type": self.head_product_type(h),
            "logits_colour": self.head_colour(h),
            "logits_pattern": self.head_pattern(h),
            "logits_index_group": self.head_index_group(h),
            "metric_delta": metric_delta,
            "refined_emb": refined_emb,
        }


class SupervisedContrastiveLoss(nn.Module):
    """Khosla et al. (2020) Supervised Contrastive Loss with zero-positive anchor safety."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        self.temperature = float(temperature)

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        product_code_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = features.shape[0]
        if bsz < 2:
            return (features * 0.0).sum()

        feats = F.normalize(features, p=2, dim=-1)
        sim = torch.matmul(feats, feats.T) / self.temperature

        eye_mask = torch.eye(bsz, dtype=torch.bool, device=feats.device)
        logits_mask = ~eye_mask

        labels_col = labels.contiguous().view(-1, 1)
        pos_mask = (labels_col == labels_col.T) & logits_mask

        if not pos_mask.any():
            return (features * 0.0).sum()

        pos_weights = pos_mask.float()
        if product_code_ids is not None:
            pcode_col = product_code_ids.contiguous().view(-1, 1)
            same_pcode = (pcode_col == pcode_col.T) & pos_mask
            pos_weights = torch.where(same_pcode, pos_weights * 1.5, pos_weights)

        logits_max, _ = sim.masked_fill(eye_mask, -1e9).max(dim=1, keepdim=True)
        logits = sim - logits_max.detach()

        exp_logits = torch.exp(logits) * logits_mask.float()
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        weight_sum = pos_weights.sum(dim=1)
        valid_anchors = weight_sum > 0.0
        if not valid_anchors.any():
            return (features * 0.0).sum()

        mean_log_prob_pos = (pos_weights[valid_anchors] * log_prob[valid_anchors]).sum(dim=1) / weight_sum[
            valid_anchors
        ]
        return -mean_log_prob_pos.mean()


class MultiTaskLoss(nn.Module):
    """Combined hierarchical multi-task CE loss + SupCon metric loss."""

    def __init__(
        self,
        loss_weights: dict[str, float] | None = None,
        supcon_weight: float = 0.5,
        supcon_temperature: float = 0.07,
        label_smoothing: float = 0.05,
        product_type_class_weights: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        cfg_w = loss_weights or {}
        self.w_type = float(cfg_w.get("product_type", 1.0))
        self.w_colour = float(cfg_w.get("colour", 0.6))
        self.w_pattern = float(cfg_w.get("pattern", 0.4))
        self.w_index = float(cfg_w.get("index_group", 0.3))
        self.w_supcon = float(supcon_weight)

        self.ce_type = nn.CrossEntropyLoss(
            weight=product_type_class_weights,
            label_smoothing=float(label_smoothing),
        )
        self.ce_colour = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))
        self.ce_pattern = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))
        self.ce_index = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))
        self.supcon = SupervisedContrastiveLoss(temperature=supcon_temperature)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        y_type: torch.Tensor,
        y_colour: torch.Tensor,
        y_pattern: torch.Tensor,
        y_index: torch.Tensor,
        y_tc_group: torch.Tensor,
        product_code_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_type = self.ce_type(outputs["logits_product_type"], y_type)
        l_colour = self.ce_colour(outputs["logits_colour"], y_colour)
        l_pattern = self.ce_pattern(outputs["logits_pattern"], y_pattern)
        l_index = self.ce_index(outputs["logits_index_group"], y_index)
        l_supcon = self.supcon(outputs["refined_emb"], y_tc_group, product_code_ids=product_code_ids)

        total = (
            self.w_type * l_type
            + self.w_colour * l_colour
            + self.w_pattern * l_pattern
            + self.w_index * l_index
            + self.w_supcon * l_supcon
        )
        breakdown = {
            "total": float(total.detach().item()),
            "ce_type": float(l_type.detach().item()),
            "ce_colour": float(l_colour.detach().item()),
            "ce_pattern": float(l_pattern.detach().item()),
            "ce_index": float(l_index.detach().item()),
            "supcon": float(l_supcon.detach().item()),
        }
        return total, breakdown


class PKGroupBatchSampler(Sampler[list[int]]):
    """Group-aware PK batch sampler guaranteeing positive `(type, colour)` pairs and full-epoch coverage."""

    def __init__(
        self,
        group_labels: Sequence[int] | np.ndarray,
        pk_groups_per_batch: int = 64,
        pk_samples_per_group: int = 4,
        seed: int = 42,
    ) -> None:
        self.labels = np.asarray(group_labels, dtype=np.int64)
        self.n_samples = len(self.labels)
        if self.n_samples == 0:
            raise ValueError("group_labels must be non-empty.")

        self.pk_groups_per_batch = max(1, int(pk_groups_per_batch))
        self.pk_samples_per_group = max(2, int(pk_samples_per_group))
        self.batch_size = min(self.n_samples, self.pk_groups_per_batch * self.pk_samples_per_group)
        self.seed = int(seed)
        self._epoch = 0

        self.group_to_indices: dict[int, np.ndarray] = {}
        buckets: dict[int, list[int]] = defaultdict(list)
        for idx, grp in enumerate(self.labels.tolist()):
            buckets[int(grp)].append(idx)
        for grp, idxs in buckets.items():
            self.group_to_indices[grp] = np.asarray(idxs, dtype=np.int64)

        self.eligible_groups = [grp for grp, idxs in self.group_to_indices.items() if len(idxs) >= 2]
        self.singleton_indices = np.asarray(
            [idxs[0] for grp, idxs in self.group_to_indices.items() if len(idxs) == 1],
            dtype=np.int64,
        )

    def __len__(self) -> int:
        return max(1, math.ceil(self.n_samples / float(self.batch_size)))

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1

        if not self.eligible_groups:
            perm = rng.permutation(self.n_samples).tolist()
            for start in range(0, self.n_samples, self.batch_size):
                yield perm[start : start + self.batch_size]
            return

        # Build K-sized (or >=2) chunks from every eligible group so all multi-sample items are covered.
        pk_chunks: list[list[int]] = []
        k = self.pk_samples_per_group
        for grp in self.eligible_groups:
            idxs = self.group_to_indices[grp].copy()
            rng.shuffle(idxs)
            for start in range(0, len(idxs), k):
                chunk = idxs[start : start + k].tolist()
                if len(chunk) == 1:
                    # Pair singleton remainder with another sample from the same group
                    partner = int(rng.choice(idxs[:-1]))
                    chunk.append(partner)
                pk_chunks.append(chunk)

        rng.shuffle(pk_chunks)

        # Spread any singleton samples thinly across batches so rare classes are still trained every epoch.
        singletons = self.singleton_indices.copy()
        rng.shuffle(singletons)
        singleton_cursor = 0

        num_batches = len(self)
        chunk_cursor = 0
        for b_idx in range(num_batches):
            batch: list[int] = []
            # Reserve up to 2 slots for singletons when singletons remain, keeping >=98% PK pairs.
            if singleton_cursor < len(singletons):
                take_s = min(2, len(singletons) - singleton_cursor, max(0, self.batch_size - k))
                batch.extend(singletons[singleton_cursor : singleton_cursor + take_s].tolist())
                singleton_cursor += take_s

            while len(batch) < self.batch_size:
                if chunk_cursor >= len(pk_chunks):
                    # Sample an extra PK chunk from eligible groups to keep batch size consistent
                    grp = int(self.eligible_groups[int(rng.integers(0, len(self.eligible_groups)))])
                    idxs = self.group_to_indices[grp]
                    chosen = rng.choice(idxs, size=min(k, len(idxs)), replace=False).tolist()
                    pk_chunks.append(chosen)
                chunk = pk_chunks[chunk_cursor]
                chunk_cursor += 1
                need = self.batch_size - len(batch)
                if len(chunk) <= need:
                    batch.extend(chunk)
                else:
                    # Keep at least 2 items when slicing so positive pair is preserved
                    if need >= 2:
                        batch.extend(chunk[:need])
                    else:
                        break

            # If singleton leftovers remain at final batch, replace tail slots or append
            while len(batch) < self.batch_size and self.eligible_groups:
                grp = int(self.eligible_groups[int(rng.integers(0, len(self.eligible_groups)))])
                idxs = self.group_to_indices[grp]
                batch.append(int(idxs[0]))

            yield batch[: self.batch_size]


def compute_capped_inverse_sqrt_weights(
    train_targets: Sequence[int] | np.ndarray,
    num_classes: int,
    power: float = 0.25,
    min_weight: float = 0.5,
    max_weight: float = 4.0,
) -> torch.Tensor:
    """Compute smoothed capped inverse-frequency weights from training counts only (no leakage)."""
    counts = np.bincount(np.asarray(train_targets, dtype=np.int64), minlength=num_classes).astype(np.float64)
    n_total = float(max(1, int(counts.sum())))
    weights = np.ones(num_classes, dtype=np.float32)
    seen = counts > 0
    if seen.any():
        n_seen = float(seen.sum())
        raw = (n_total / (n_seen * np.maximum(counts, 1.0))) ** power
        raw = np.clip(raw, min_weight, max_weight)
        weights = np.where(seen, raw, 1.0).astype(np.float32)
    return torch.from_numpy(weights)


def _l2_normalize_np(arr: np.ndarray) -> np.ndarray:
    arr_f = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr_f, axis=-1, keepdims=True)
    return arr_f / np.maximum(norms, 1e-12)


def rerank_visual_candidates(
    query_orig_vec: np.ndarray,
    query_refined_vec: np.ndarray,
    query_attr_probs: dict[str, np.ndarray],
    cand_orig_vecs: np.ndarray,
    cand_refined_vecs: np.ndarray,
    cand_attr_indices: dict[str, np.ndarray],
    weights: dict[str, float],
) -> dict[str, np.ndarray]:
    """Stage 3.5 Hierarchical Visual Re-ranker on Top-M Qdrant candidates (M <= 50)."""
    q_orig = _l2_normalize_np(query_orig_vec.reshape(-1))
    q_ref = _l2_normalize_np(query_refined_vec.reshape(-1))
    c_orig = _l2_normalize_np(cand_orig_vecs)
    c_ref = _l2_normalize_np(cand_refined_vecs)

    n_cand = c_orig.shape[0]
    visual_scores = (c_orig @ q_orig).astype(np.float32)
    metric_scores = (c_ref @ q_ref).astype(np.float32)

    attr_scores = np.zeros(n_cand, dtype=np.float32)
    for attr_key in ("product_type", "colour", "pattern", "index_group"):
        w_attr = float(weights.get(attr_key, 0.0))
        if w_attr == 0.0 or attr_key not in query_attr_probs or attr_key not in cand_attr_indices:
            continue
        probs = np.asarray(query_attr_probs[attr_key], dtype=np.float32).reshape(-1)
        idx_arr = np.asarray(cand_attr_indices[attr_key], dtype=np.int64).reshape(-1)
        valid = (idx_arr >= 0) & (idx_arr < len(probs))
        safe_idx = np.clip(idx_arr, 0, max(0, len(probs) - 1))
        matched_probs = np.where(valid, probs[safe_idx], 0.0).astype(np.float32)
        attr_scores += w_attr * matched_probs

    final_scores = (
        float(weights.get("vis", 1.0)) * visual_scores
        + float(weights.get("metric", 0.0)) * metric_scores
        + attr_scores
    ).astype(np.float32)
    order = np.argsort(-final_scores, kind="mergesort")
    return {
        "final_scores": final_scores,
        "visual_scores": visual_scores,
        "metric_scores": metric_scores,
        "attr_scores": attr_scores,
        "order": order,
    }


class AttrMetricHeadONNXExportWrapper(nn.Module):
    """Wrapper with fixed `alpha` returning 5 flat tensors for ONNX Runtime CPU serving."""

    def __init__(self, head: MultiTaskFashionAttrMetricHead, fixed_alpha: float = 0.3) -> None:
        super().__init__()
        self.head = head
        self.fixed_alpha = float(fixed_alpha)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.head(x, alpha=self.fixed_alpha)
        return (
            out["logits_product_type"],
            out["logits_colour"],
            out["logits_pattern"],
            out["logits_index_group"],
            out["refined_emb"],
        )


def export_attr_metric_head_to_onnx(
    head: MultiTaskFashionAttrMetricHead,
    output_path: str | Path,
    fixed_alpha: float = 0.3,
    opset: int = 17,
) -> Path:
    """Export MultiTaskFashionAttrMetricHead to FP32 ONNX for CPUExecutionProvider."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    was_training = head.training
    cpu_head = head.eval().to("cpu")
    wrapper = AttrMetricHeadONNXExportWrapper(cpu_head, fixed_alpha=fixed_alpha).eval()
    dummy_x = torch.randn(1, cpu_head.input_dim, dtype=torch.float32)

    output_names = [
        "logits_product_type",
        "logits_colour",
        "logits_pattern",
        "logits_index_group",
        "refined_emb",
    ]
    dynamic_axes = {"visual_emb": {0: "batch"}}
    for name in output_names:
        dynamic_axes[name] = {0: "batch"}

    torch.onnx.export(
        wrapper,
        (dummy_x,),
        str(out_p),
        input_names=["visual_emb"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=int(opset),
        do_constant_folding=True,
    )
    if was_training:
        head.train()
    return out_p


def verify_attr_metric_head_onnx(
    head: MultiTaskFashionAttrMetricHead,
    onnx_path: str | Path,
    fixed_alpha: float = 0.3,
    batch_size: int = 51,
    seed: int = 42,
    num_runs: int = 100,
) -> dict[str, Any]:
    """Verify ONNX graph, PyTorch<->ORT parity (max_abs_diff < 1e-4), and CPU latency on batch=51."""
    import onnx
    import onnxruntime as ort

    model_path = Path(onnx_path)
    onnx_model = onnx.load(str(model_path))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    active_providers = list(session.get_providers())

    rng = np.random.default_rng(seed)
    x_np = _l2_normalize_np(rng.standard_normal((batch_size, head.input_dim)).astype(np.float32))

    cpu_head = head.eval().to("cpu")
    with torch.inference_mode():
        pt_out = cpu_head(torch.from_numpy(x_np), alpha=fixed_alpha)

    pt_arrays = [
        pt_out["logits_product_type"].numpy(),
        pt_out["logits_colour"].numpy(),
        pt_out["logits_pattern"].numpy(),
        pt_out["logits_index_group"].numpy(),
        pt_out["refined_emb"].numpy(),
    ]
    ort_arrays = session.run(None, {"visual_emb": x_np})
    output_names = [
        "logits_product_type",
        "logits_colour",
        "logits_pattern",
        "logits_index_group",
        "refined_emb",
    ]
    per_output_max_diff = {
        name: round(float(np.max(np.abs(a - b))), 8)
        for name, a, b in zip(output_names, pt_arrays, ort_arrays)
    }
    max_abs_diff = float(max(per_output_max_diff.values()))

    for _ in range(10):
        session.run(None, {"visual_emb": x_np})

    latencies_ms: list[float] = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        session.run(None, {"visual_emb": x_np})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "onnx_path": str(model_path).replace("\\", "/"),
        "model_size_mb": round(model_path.stat().st_size / (1024.0 * 1024.0), 3),
        "onnx_checker_passed": True,
        "provider": active_providers[0] if active_providers else "unknown",
        "dtype": "float32",
        "vram_mb": 0.0,
        "fixed_alpha": float(fixed_alpha),
        "parity_batch_size": int(batch_size),
        "max_abs_diff": round(max_abs_diff, 8),
        "per_output_max_abs_diff": per_output_max_diff,
        "parity_passed": max_abs_diff < 1e-4,
        "latency_batch51_mean_ms": round(float(np.mean(arr)), 4),
        "latency_batch51_p50_ms": round(float(np.percentile(arr, 50)), 4),
        "latency_batch51_p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_arr = np.exp(shifted)
    return (exp_arr / np.maximum(np.sum(exp_arr, axis=-1, keepdims=True), 1e-12)).astype(np.float32)


class AttrMetricHeadONNXRunner:
    """CPU ONNX Runtime wrapper for Stage 2.5 Attribute Prediction & Stage 3.5 Metric Refinement."""

    def __init__(
        self,
        onnx_path: str | Path = "models/fashion_attr_metric_head.onnx",
        meta_path: str | Path = "models/fashion_attr_metric_head.meta.json",
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.meta_path = Path(meta_path)
        if not self.meta_path.exists():
            raise FileNotFoundError(f"AttrMetricHead sidecar metadata not found: {self.meta_path}")
        self.meta: dict[str, Any] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.selected_alpha: float = float(self.meta.get("selected_alpha", 0.7))
        self.selected_rerank_weights: dict[str, float] = {
            str(k): float(v) for k, v in dict(self.meta.get("selected_rerank_weights", {})).items()
        }
        self.vocabs: dict[str, list[str]] = {
            str(k): [str(v) for v in vals] for k, vals in dict(self.meta.get("vocabs", {})).items()
        }
        self.label_to_idx: dict[str, dict[str, int]] = {
            attr_k: {lbl: i for i, lbl in enumerate(lbls)} for attr_k, lbls in self.vocabs.items()
        }
        onnx_io = dict(self.meta.get("onnx_io", {}))
        self.input_name: str = str(onnx_io.get("input_name", "visual_emb"))
        self.output_names: list[str] = [
            str(x)
            for x in onnx_io.get(
                "output_names",
                [
                    "logits_product_type",
                    "logits_colour",
                    "logits_pattern",
                    "logits_index_group",
                    "refined_emb",
                ],
            )
        ]
        self.input_dim: int = int(self.meta.get("config", {}).get("input_dim", 768))
        self._session: Any = None

    def load(self) -> None:
        """Lazily initialize ONNX Runtime CPU session (imports torch first for Windows DLL hygiene)."""
        if self._session is not None:
            return
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"AttrMetricHead ONNX model not found: {self.onnx_path}")
        import torch as _torch  # noqa: F401
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])

    def unload(self) -> None:
        """Release ONNX Runtime session from memory."""
        self._session = None
        gc.collect()

    def predict_batch(self, visual_embs: np.ndarray, batch_size: int = 2048) -> dict[str, np.ndarray]:
        """Run batched Stage 2.5/3.5 inference on `(N, 768)` embeddings using CPUExecutionProvider."""
        if self._session is None:
            self.load()

        embs = np.asarray(visual_embs, dtype=np.float32)
        if embs.ndim == 1:
            embs = embs.reshape(1, -1)
        n = int(embs.shape[0])
        if n == 0:
            return {
                "probs_product_type": np.empty((0, len(self.vocabs.get("product_type", []))), dtype=np.float32),
                "probs_colour": np.empty((0, len(self.vocabs.get("colour", []))), dtype=np.float32),
                "probs_pattern": np.empty((0, len(self.vocabs.get("pattern", []))), dtype=np.float32),
                "probs_index_group": np.empty((0, len(self.vocabs.get("index_group", []))), dtype=np.float32),
                "refined_emb": np.empty((0, self.input_dim), dtype=np.float32),
            }

        p_type: list[np.ndarray] = []
        p_col: list[np.ndarray] = []
        p_pat: list[np.ndarray] = []
        p_idx: list[np.ndarray] = []
        ref_list: list[np.ndarray] = []

        for start in range(0, n, int(batch_size)):
            xb = np.ascontiguousarray(_l2_normalize_np(embs[start : start + int(batch_size)]), dtype=np.float32)
            outs = self._session.run(self.output_names, {self.input_name: xb})
            out_map = dict(zip(self.output_names, outs))
            p_type.append(_softmax_np(out_map["logits_product_type"]))
            p_col.append(_softmax_np(out_map["logits_colour"]))
            p_pat.append(_softmax_np(out_map["logits_pattern"]))
            p_idx.append(_softmax_np(out_map["logits_index_group"]))
            ref_list.append(_l2_normalize_np(out_map["refined_emb"]))

        return {
            "probs_product_type": np.vstack(p_type).astype(np.float32),
            "probs_colour": np.vstack(p_col).astype(np.float32),
            "probs_pattern": np.vstack(p_pat).astype(np.float32),
            "probs_index_group": np.vstack(p_idx).astype(np.float32),
            "refined_emb": np.vstack(ref_list).astype(np.float32),
        }

    def predict_top1_attributes(self, single_probs: dict[str, np.ndarray]) -> PredictedAttributes:
        """Convert single-query probability vectors into `PredictedAttributes` dataclass."""
        preds: dict[str, AttributePrediction] = {}
        for attr_key, prob_key in (
            ("product_type", "probs_product_type"),
            ("colour", "probs_colour"),
            ("pattern", "probs_pattern"),
            ("index_group", "probs_index_group"),
        ):
            arr = np.asarray(single_probs[prob_key], dtype=np.float32).reshape(-1)
            vocab = self.vocabs[attr_key]
            top_i = int(np.argmax(arr))
            conf = min(1.0, max(0.0, float(arr[top_i])))
            preds[attr_key] = AttributePrediction(label=str(vocab[top_i]), confidence=round(conf, 4))

        return PredictedAttributes(
            product_type=preds["product_type"],
            colour=preds["colour"],
            pattern=preds["pattern"],
            index_group=preds["index_group"],
        )
