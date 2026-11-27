"""L4 Deep Learning RecSys: Two-Tower Neural Retrieval Model with Frozen Visual Embeddings.

Solves Technical Bottleneck #2 in `docs/ke_hoach_ban_dau/nhan_xet_va_chinh_sua_plan_v2.md`:
- Uses sequence length `N = 15` (instead of 30) and a lightweight 1-layer Attention Pooling
  instead of a heavy multi-layer Transformer so training with batch_size=512 fits easily
  inside < 3.0 GB VRAM on the laptop RTX 4060 (8GB VRAM).
- Supports all 3 mandatory Ablation variants:
  1. `id_only`: Item represented only by learned `article_idx` embedding.
  2. `id_plus_meta`: Item represented by `article_idx` + `product_type` + `colour` embeddings.
  3. `id_meta_visual`: Item represented by ID + metadata + projected CLIP/SigLIP visual vector (solves Cold-Start Items!).
"""

from __future__ import annotations

import copy
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AblationMode = Literal["id_only", "id_plus_meta", "id_meta_visual"]


class ItemTower(nn.Module):
    """Encodes an article into a 64-d L2-normalized vector using ID, metadata, and visual features."""

    def __init__(
        self,
        num_items: int,
        num_product_types: int = 140,
        num_colours: int = 60,
        visual_embeddings: torch.Tensor | None = None,
        embed_dim: int = 64,
        mode: AblationMode = "id_meta_visual",
        id_dropout_prob: float = 0.15,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.id_dropout_prob = id_dropout_prob
        self.item_id_emb = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.oov_item_emb = nn.Parameter(torch.randn(1, embed_dim) * 0.02)

        in_dim = embed_dim
        if mode in ("id_plus_meta", "id_meta_visual"):
            self.ptype_emb = nn.Embedding(num_product_types + 1, 16, padding_idx=0)
            self.colour_emb = nn.Embedding(num_colours + 1, 16, padding_idx=0)
            in_dim += 32

        if mode == "id_meta_visual":
            if visual_embeddings is None:
                raise ValueError("`visual_embeddings` tensor is required for mode='id_meta_visual'")
            self.visual_table = nn.Embedding.from_pretrained(
                visual_embeddings, freeze=True, padding_idx=0
            )
            vis_dim = visual_embeddings.shape[1]
            self.visual_proj = nn.Linear(vis_dim, embed_dim)
            in_dim += embed_dim

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(
        self,
        item_idx: torch.Tensor,
        ptype_idx: torch.Tensor | None = None,
        colour_idx: torch.Tensor | None = None,
        visual_vec_override: torch.Tensor | None = None,
        is_cold_start_item: torch.Tensor | None = None,
    ) -> torch.Tensor:
        id_vec = self.item_id_emb(item_idx)
        # During training in content-aware modes, randomly drop item ID or use OOV token for cold-start items
        if self.mode in ("id_plus_meta", "id_meta_visual"):
            if is_cold_start_item is not None:
                cold_mask = is_cold_start_item.unsqueeze(-1).to(torch.bool)
                id_vec = torch.where(cold_mask, self.oov_item_emb.expand_as(id_vec), id_vec)
            elif self.training and self.id_dropout_prob > 0.0:
                drop_mask = (
                    torch.rand(item_idx.shape, device=item_idx.device) < self.id_dropout_prob
                ) & (item_idx > 0)
                id_vec = torch.where(
                    drop_mask.unsqueeze(-1), self.oov_item_emb.expand_as(id_vec), id_vec
                )

        parts = [id_vec]
        if self.mode in ("id_plus_meta", "id_meta_visual"):
            if ptype_idx is None or colour_idx is None:
                raise ValueError("ptype_idx and colour_idx are required for metadata modes.")
            parts.append(self.ptype_emb(ptype_idx))
            parts.append(self.colour_emb(colour_idx))

        if self.mode == "id_meta_visual":
            raw_vis = (
                visual_vec_override
                if visual_vec_override is not None
                else self.visual_table(item_idx)
            )
            vis_feat = self.visual_proj(raw_vis)
            parts.append(vis_feat)

        x = torch.cat(parts, dim=-1)
        out = self.mlp(x)
        # Zero out strictly padded sequence slots (where item_idx == 0 and no override is provided)
        if visual_vec_override is None:
            non_pad = (item_idx != 0)
            if is_cold_start_item is not None:
                non_pad = non_pad | is_cold_start_item.to(torch.bool)
            out = F.normalize(out, p=2, dim=-1, eps=1e-12) * non_pad.unsqueeze(-1).to(out.dtype)
            return out
        return F.normalize(out, p=2, dim=-1, eps=1e-12)


class UserTower(nn.Module):
    """Encodes a user's recent N=15 item sequence + recency + age bucket into a 64-d L2-normalized vector."""

    def __init__(
        self,
        embed_dim: int = 64,
        num_age_buckets: int = 5,
        num_heads: int = 2,
        max_seq_len: int = 15,
        decay_lambda: float = 0.15,
    ) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.decay_lambda = decay_lambda
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.empty_history_emb = nn.Parameter(torch.randn(1, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=0.1, batch_first=True
        )
        self.age_emb = nn.Embedding(num_age_buckets + 1, 16, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim + 16, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(
        self,
        history_item_vecs: torch.Tensor,
        history_padding_mask: torch.Tensor,
        age_bucket_idx: torch.Tensor,
        history_decay_days: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute L2-normalized user representation with position/time-decay and safe empty-history fallback.

        Args:
            history_item_vecs: Tensor of shape (B, N, D) from ItemTower (index 0 = most recent item).
            history_padding_mask: Bool tensor of shape (B, N), True where padded (0).
            age_bucket_idx: Long tensor of shape (B,).
            history_decay_days: Optional float tensor of shape (B, N) with days elapsed since purchase.
        """
        bsz, seq_len, _ = history_item_vecs.shape
        pos_ids = torch.arange(seq_len, device=history_item_vecs.device).clamp(
            max=self.max_seq_len - 1
        )
        seq_input = history_item_vecs + self.pos_emb(pos_ids).unsqueeze(0)

        # Prevent NaN in MultiheadAttention when an entire row is True (branchless for ONNX tracer safety)
        all_empty = history_padding_mask.all(dim=1)  # (B,)
        first_col = history_padding_mask[:, :1] & (~all_empty.unsqueeze(1))
        safe_key_mask = torch.cat([first_col, history_padding_mask[:, 1:]], dim=1)

        attn_out, _ = self.attn(
            seq_input,
            seq_input,
            seq_input,
            key_padding_mask=safe_key_mask,
        )

        # Recency time-decay weights: either explicit elapsed days or rank-based exponential decay
        if history_decay_days is not None:
            recency_w = torch.exp(-self.decay_lambda * history_decay_days.clamp(min=0.0))
        else:
            rank_steps = pos_ids.to(attn_out.dtype).unsqueeze(0).expand(bsz, seq_len)
            recency_w = torch.exp(-self.decay_lambda * rank_steps)

        valid_weights = (recency_w * (~history_padding_mask).to(attn_out.dtype)).unsqueeze(-1)
        denom = valid_weights.sum(dim=1).clamp(min=1e-12)
        pooled = (attn_out * valid_weights).sum(dim=1) / denom

        # Replace empty-history rows with learned cold-start user embedding unconditionally (branchless for ONNX)
        pooled = torch.where(
            all_empty.unsqueeze(-1),
            self.empty_history_emb.to(pooled.dtype).expand_as(pooled),
            pooled,
        )

        x = torch.cat([pooled, self.age_emb(age_bucket_idx)], dim=-1)
        out = self.mlp(x)
        return F.normalize(out, p=2, dim=-1, eps=1e-12)


def compute_mixed_negative_infonce_loss(
    user_vecs: torch.Tensor,
    pos_item_vecs: torch.Tensor,
    pos_item_ids: torch.Tensor,
    rand_neg_vecs: torch.Tensor | None = None,
    rand_neg_ids: torch.Tensor | None = None,
    temperature: float = 0.05,
) -> torch.Tensor:
    """Compute float32 InfoNCE loss with Mixed Negative Sampling and same-item false-negative masking."""
    with torch.amp.autocast(device_type=user_vecs.device.type, enabled=False):
        u = user_vecs.float()
        v_pos = pos_item_vecs.float()
        inv_temp = 1.0 / max(float(temperature), 1e-6)

        inbatch_logits = (u @ v_pos.T) * inv_temp  # (B, B)
        bsz = int(pos_item_ids.shape[0])
        diag_mask = torch.eye(bsz, dtype=torch.bool, device=pos_item_ids.device)
        same_inbatch = (pos_item_ids.unsqueeze(1) == pos_item_ids.unsqueeze(0)) & (~diag_mask)
        inbatch_logits = inbatch_logits.masked_fill(same_inbatch, -1e9)

        if rand_neg_vecs is not None and rand_neg_ids is not None and rand_neg_vecs.numel() > 0:
            v_neg = rand_neg_vecs.float()
            neg_logits = (u @ v_neg.T) * inv_temp  # (B, K_neg)
            same_neg = pos_item_ids.unsqueeze(1) == rand_neg_ids.unsqueeze(0)
            neg_logits = neg_logits.masked_fill(same_neg, -1e9)
            logits = torch.cat([inbatch_logits, neg_logits], dim=1)
        else:
            logits = inbatch_logits

        targets = torch.arange(bsz, dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, targets)


class TwoTowerRetrievalModel(nn.Module):
    """Unified wrapper combining ItemTower and UserTower for training and catalog encoding."""

    def __init__(
        self,
        item_tower: ItemTower,
        user_tower: UserTower,
        temperature: float = 0.05,
    ) -> None:
        super().__init__()
        self.item_tower = item_tower
        self.user_tower = user_tower
        self.temperature = float(temperature)

    def encode_users(
        self,
        hist_item_idx: torch.Tensor,
        hist_ptype_idx: torch.Tensor,
        hist_colour_idx: torch.Tensor,
        hist_padding_mask: torch.Tensor,
        age_bucket_idx: torch.Tensor,
        hist_decay_days: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a batch of user histories into L2-normalized vectors of shape `(B, D)`."""
        hist_vecs = self.item_tower(hist_item_idx, hist_ptype_idx, hist_colour_idx)
        decay = hist_decay_days.float() if hist_decay_days is not None else None
        return self.user_tower(hist_vecs, hist_padding_mask, age_bucket_idx, decay)

    @torch.no_grad()
    def encode_all_items(
        self,
        item_indices: torch.Tensor,
        ptype_indices: torch.Tensor,
        colour_indices: torch.Tensor,
        is_cold_start_mask: torch.Tensor | None = None,
        batch_size: int = 4096,
    ) -> torch.Tensor:
        """Encode full catalog item tensors in mini-batches without exceeding VRAM."""
        was_training = self.item_tower.training
        self.item_tower.eval()
        chunks: list[torch.Tensor] = []
        n_total = int(item_indices.shape[0])
        for start in range(0, n_total, int(batch_size)):
            end = min(start + int(batch_size), n_total)
            cold_slice = (
                is_cold_start_mask[start:end] if is_cold_start_mask is not None else None
            )
            vec = self.item_tower(
                item_indices[start:end],
                ptype_indices[start:end],
                colour_indices[start:end],
                is_cold_start_item=cold_slice,
            )
            chunks.append(vec.float())
        if was_training:
            self.item_tower.train()
        return torch.cat(chunks, dim=0)


def export_user_tower_to_onnx(
    user_tower: UserTower,
    output_path: str | Path,
    max_seq_len: int = 15,
    embed_dim: int = 64,
    opset_version: int = 17,
) -> Path:
    """Export branchless `UserTower` to FP32 ONNX (opset<=17, ir_version<=11) for CPU serving."""
    import onnx

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cpu_tower = copy.deepcopy(user_tower).cpu().eval()
    # Mixed dummy batch: row 0 normal sequence, row 1 all-empty cold-start history
    dummy_vecs = torch.randn((2, max_seq_len, embed_dim), dtype=torch.float32)
    dummy_mask = torch.zeros((2, max_seq_len), dtype=torch.bool)
    dummy_mask[0, 5:] = True
    dummy_mask[1, :] = True
    dummy_age = torch.tensor([1, 2], dtype=torch.long)
    dummy_decay = torch.zeros((2, max_seq_len), dtype=torch.float32)

    prev_mha_fastpath = (
        bool(torch.backends.mha.get_fastpath_enabled())
        if hasattr(torch.backends, "mha")
        else None
    )
    try:
        if prev_mha_fastpath is not None:
            torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad():
            torch.onnx.export(
                cpu_tower,
                (dummy_vecs, dummy_mask, dummy_age, dummy_decay),
                str(out_p),
                input_names=[
                    "history_item_vecs",
                    "history_padding_mask",
                    "age_bucket_idx",
                    "history_decay_days",
                ],
                output_names=["user_emb"],
                dynamic_axes={
                    "history_item_vecs": {0: "batch_size"},
                    "history_padding_mask": {0: "batch_size"},
                    "age_bucket_idx": {0: "batch_size"},
                    "history_decay_days": {0: "batch_size"},
                    "user_emb": {0: "batch_size"},
                },
                opset_version=int(opset_version),
                do_constant_folding=True,
            )
    finally:
        if prev_mha_fastpath is not None:
            torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)

    proto = onnx.load(str(out_p))
    if int(proto.ir_version) > 11:
        proto.ir_version = min(int(proto.ir_version), 10)
        onnx.save(proto, str(out_p))
    onnx.checker.check_model(str(out_p))
    return out_p


def verify_user_tower_onnx(
    user_tower: UserTower,
    onnx_path: str | Path,
    max_seq_len: int = 15,
    embed_dim: int = 64,
    num_runs: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify ONNX parity on BOTH normal & all-empty histories and benchmark CPU batch=1 latency."""
    import onnx
    import onnxruntime as ort

    onnx_p = Path(onnx_path)
    proto = onnx.load(str(onnx_p))
    onnx.checker.check_model(str(onnx_p))
    ir_version = int(proto.ir_version)
    opset = max((int(imp.version) for imp in proto.opset_import), default=0)

    cpu_tower = copy.deepcopy(user_tower).cpu().eval()
    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(seed)

    def _run_parity(vecs_np: np.ndarray, mask_np: np.ndarray, age_np: np.ndarray, decay_np: np.ndarray) -> tuple[float, int, float]:
        with torch.no_grad():
            pt_out = cpu_tower(
                torch.from_numpy(vecs_np),
                torch.from_numpy(mask_np),
                torch.from_numpy(age_np),
                torch.from_numpy(decay_np),
            ).numpy()
        ort_out = sess.run(
            ["user_emb"],
            {
                "history_item_vecs": vecs_np,
                "history_padding_mask": mask_np,
                "age_bucket_idx": age_np,
                "history_decay_days": decay_np,
            },
        )[0]
        nan_cnt = int((~np.isfinite(ort_out)).sum())
        max_diff = float(np.max(np.abs(pt_out - ort_out))) if nan_cnt == 0 else float("inf")
        norms = np.linalg.norm(ort_out, axis=-1)
        norm_err = float(np.max(np.abs(norms - 1.0))) if nan_cnt == 0 else float("inf")
        return max_diff, nan_cnt, norm_err

    # Case 1: Normal user histories (mixed lengths 1..max_seq_len)
    b_norm = 16
    norm_vecs = rng.normal(0.0, 0.25, size=(b_norm, max_seq_len, embed_dim)).astype(np.float32)
    norm_vecs /= np.maximum(np.linalg.norm(norm_vecs, axis=-1, keepdims=True), 1e-12)
    norm_mask = np.zeros((b_norm, max_seq_len), dtype=bool)
    for row_i in range(b_norm):
        valid_len = int((row_i % max_seq_len) + 1)
        if valid_len < max_seq_len:
            norm_mask[row_i, valid_len:] = True
            norm_vecs[row_i, valid_len:] = 0.0
    norm_age = rng.integers(0, int(cpu_tower.age_emb.num_embeddings), size=(b_norm,), dtype=np.int64)
    norm_decay = rng.uniform(0.0, 60.0, size=(b_norm, max_seq_len)).astype(np.float32)
    norm_decay[norm_mask] = 0.0
    normal_diff, normal_nans, normal_norm_err = _run_parity(norm_vecs, norm_mask, norm_age, norm_decay)

    # Case 2: Completely empty user histories (all True padding mask!)
    b_empty = 8
    empty_vecs = np.zeros((b_empty, max_seq_len, embed_dim), dtype=np.float32)
    empty_mask = np.ones((b_empty, max_seq_len), dtype=bool)
    empty_age = rng.integers(0, int(cpu_tower.age_emb.num_embeddings), size=(b_empty,), dtype=np.int64)
    empty_decay = np.zeros((b_empty, max_seq_len), dtype=np.float32)
    empty_diff, empty_nans, empty_norm_err = _run_parity(empty_vecs, empty_mask, empty_age, empty_decay)

    # Latency benchmark (batch_size=1, 20 warmup + num_runs)
    b1_feed = {
        "history_item_vecs": norm_vecs[:1].copy(),
        "history_padding_mask": norm_mask[:1].copy(),
        "age_bucket_idx": norm_age[:1].copy(),
        "history_decay_days": norm_decay[:1].copy(),
    }
    for _ in range(20):
        sess.run(["user_emb"], b1_feed)
    lat_ms: list[float] = []
    for _ in range(int(num_runs)):
        t0 = time.perf_counter()
        sess.run(["user_emb"], b1_feed)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_arr = np.asarray(lat_ms, dtype=np.float64)

    passed = bool(
        ir_version <= 11
        and normal_nans == 0
        and empty_nans == 0
        and normal_diff < 1e-4
        and empty_diff < 1e-4
        and normal_norm_err < 1e-4
        and empty_norm_err < 1e-4
    )
    return {
        "onnx_path": onnx_p.as_posix(),
        "onnx_size_mb": round(onnx_p.stat().st_size / (1024.0 * 1024.0), 4),
        "opset_version": opset,
        "ir_version": ir_version,
        "normal_max_abs_diff": round(normal_diff, 8),
        "normal_nan_count": normal_nans,
        "empty_history_max_abs_diff": round(empty_diff, 8),
        "empty_history_nan_count": empty_nans,
        "empty_history_norm_max_err": round(empty_norm_err, 8),
        "parity_passed": passed,
        "num_latency_runs": int(num_runs),
        "cpu_mean_ms": round(float(np.mean(lat_arr)), 4),
        "cpu_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "cpu_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "vram_mb": 0.0,
    }
