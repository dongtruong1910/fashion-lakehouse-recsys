"""Hybrid Real-Time Recommendation Engine (`L4`): Two-Tower ONNX CPU + Redis + LightGBM Ranker.

Implements Section 4.4 of `member2_wp6_backend_serving_brief.md` and `DATA_CONTRACTS.md` Section 7.2.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from src.contracts.schemas import RecommendationResponse, ScoredProductItem
from src.recsys.feature_utils import age_to_bucket, build_online_candidate_features
from src.recsys.lgbm_ranker import UnifiedLGBMRanker
from src.utils.config import PROJECT_ROOT, get_model_config, get_paths_config
from src.utils.id_utils import normalize_article_id, validate_customer_id


def _resolve_repo_path(path_value: str | Path) -> Path:
    p = Path(path_value)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _decode_str(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


class TwoTowerUserONNXRunner:
    """CPU ONNX Runtime runner for `models/two_tower_user.onnx` (p95 ~0.18 ms, 0 MB VRAM)."""

    def __init__(
        self,
        onnx_path: str | Path | None = None,
        meta_path: str | Path | None = None,
    ) -> None:
        model_paths = get_paths_config()["models"]
        self.onnx_path = _resolve_repo_path(onnx_path or model_paths["twotower_user_onnx"])
        self.meta_path = _resolve_repo_path(meta_path or model_paths["twotower_user_meta"])
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Two-Tower user metadata not found: {self.meta_path}")

        self.meta: dict[str, Any] = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.embed_dim: int = int(self.meta.get("embed_dim", 64))
        self.max_seq_len: int = int(self.meta.get("max_seq_len", 15))
        self.unk_age_idx: int = int(self.meta.get("unk_age_idx", 0))
        self.age_bucket_to_idx: dict[str, int] = {
            str(k): int(v) for k, v in dict(self.meta.get("age_bucket_to_idx", {})).items()
        }
        self._session: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        if self._session is not None:
            return
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Two-Tower user ONNX model not found: {self.onnx_path}")
        try:
            import torch as _torch  # noqa: F401  # Windows CUDA/cuDNN DLL guard before ORT
        except Exception:
            pass
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])

    def unload(self) -> None:
        self._session = None
        gc.collect()

    def encode_user(
        self,
        recent_article_ids: Sequence[str] | None = None,
        catalog_store: Any | None = None,
        age_bucket: str | None = None,
        decay_days: Sequence[float] | None = None,
        history_vectors: np.ndarray | None = None,
    ) -> np.ndarray:
        """Encode user's recent items (up to 15, index 0 = most recent) + age bucket into a 64-d unit vector."""
        if self._session is None:
            self.load()

        seq_len = self.max_seq_len
        dim = self.embed_dim

        hist_vecs = np.zeros((1, seq_len, dim), dtype=np.float32)
        pad_mask = np.ones((1, seq_len), dtype=bool)  # True = padded slot
        decay_arr = np.zeros((1, seq_len), dtype=np.float32)

        valid_vecs: list[np.ndarray] = []
        valid_decays: list[float] = []

        if history_vectors is not None and len(history_vectors) > 0:
            arr = np.asarray(history_vectors, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            for idx in range(min(seq_len, arr.shape[0])):
                v = arr[idx]
                if v.shape[0] == dim and np.isfinite(v).all() and float(np.linalg.norm(v)) > 1e-12:
                    valid_vecs.append(v)
                    d_val = (
                        float(decay_days[idx])
                        if decay_days is not None and idx < len(decay_days)
                        else float(idx) * 0.01
                    )
                    valid_decays.append(max(0.0, d_val))
        elif recent_article_ids and catalog_store is not None:
            for idx, raw_aid in enumerate(list(recent_article_ids)[:seq_len]):
                vec = catalog_store.get_tt_vector(raw_aid)
                if vec is None:
                    continue
                v = np.asarray(vec, dtype=np.float32).reshape(-1)
                if v.shape[0] == dim and np.isfinite(v).all() and float(np.linalg.norm(v)) > 1e-12:
                    valid_vecs.append(v)
                    d_val = (
                        float(decay_days[idx])
                        if decay_days is not None and idx < len(decay_days)
                        else float(idx) * 0.01
                    )
                    valid_decays.append(max(0.0, d_val))

        for pos, (v, d_val) in enumerate(zip(valid_vecs[:seq_len], valid_decays[:seq_len])):
            hist_vecs[0, pos] = v
            pad_mask[0, pos] = False
            decay_arr[0, pos] = d_val

        age_idx = self.age_bucket_to_idx.get(str(age_bucket or "").strip(), self.unk_age_idx)
        age_arr = np.asarray([age_idx], dtype=np.int64)

        outs = self._session.run(
            ["user_emb"],
            {
                "history_item_vecs": hist_vecs,
                "history_padding_mask": pad_mask,
                "age_bucket_idx": age_arr,
                "history_decay_days": decay_arr,
            },
        )
        emb = np.asarray(outs[0][0], dtype=np.float32).reshape(-1)
        emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-12:
            emb = (emb / norm).astype(np.float32)
        return emb


class HybridRecSysService:
    """Real-time L4 Recommender combining Redis session signals, Two-Tower ONNX, and LightGBM L4."""

    def __init__(
        self,
        catalog_store: Any,
        redis_client: Any | None = None,
        two_tower_runner: TwoTowerUserONNXRunner | None = None,
        lgbm_ranker: UnifiedLGBMRanker | None = None,
        candidate_pool_size: int | None = None,
        enable_lazy_redis: bool = True,
    ) -> None:
        rec_cfg = get_model_config()["recsys"]
        model_paths = get_paths_config()["models"]

        self.catalog_store = catalog_store
        self.candidate_pool_size = int(candidate_pool_size or rec_cfg.get("candidate_pool_size", 120))
        self.enable_lazy_redis = bool(enable_lazy_redis)
        self._redis_client: Any | None = redis_client
        self._redis_injected: bool = redis_client is not None

        self._two_tower_runner: TwoTowerUserONNXRunner | None = two_tower_runner
        self._lgbm_ranker: UnifiedLGBMRanker | None = lgbm_ranker
        self._lgbm_path: Path = _resolve_repo_path(model_paths["lgbm_ranker"])

    def _get_redis(self) -> Any | None:
        if self._redis_client is not None:
            return self._redis_client
        if not self.enable_lazy_redis:
            return None
        try:
            import redis

            self._redis_client = redis.Redis(
                host=os.getenv("REDIS_HOST", "localhost"),
                port=int(os.getenv("REDIS_PORT", "6379")),
                db=int(os.getenv("REDIS_DB", "0")),
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            return self._redis_client
        except Exception:
            return None

    def get_two_tower_runner(self) -> TwoTowerUserONNXRunner | None:
        if self._two_tower_runner is None:
            try:
                runner = TwoTowerUserONNXRunner()
                if runner.onnx_path.exists():
                    runner.load()
                    self._two_tower_runner = runner
            except Exception:
                return None
        elif hasattr(self._two_tower_runner, "load") and not getattr(
            self._two_tower_runner, "is_loaded", True
        ):
            try:
                self._two_tower_runner.load()
            except Exception:
                return None
        return self._two_tower_runner

    def get_lgbm_ranker(self) -> UnifiedLGBMRanker | None:
        if self._lgbm_ranker is None:
            if self._lgbm_path.exists():
                try:
                    ranker = UnifiedLGBMRanker(model_path=self._lgbm_path)
                    ranker.load()
                    self._lgbm_ranker = ranker
                except Exception:
                    return None
        elif getattr(self._lgbm_ranker, "booster", None) is None and hasattr(
            self._lgbm_ranker, "load"
        ):
            try:
                self._lgbm_ranker.load()
            except Exception:
                return None
        return self._lgbm_ranker

    def get_model_status(self) -> dict[str, Any]:
        tt_loaded = self._two_tower_runner is not None and bool(
            getattr(self._two_tower_runner, "is_loaded", True)
        )
        lgbm_loaded = self._lgbm_ranker is not None and (
            getattr(self._lgbm_ranker, "booster", None) is not None
            or not isinstance(self._lgbm_ranker, UnifiedLGBMRanker)
        )
        return {
            "two_tower_user": {"loaded": tt_loaded, "device": "cpu"},
            "lgbm_ranker": {"loaded": lgbm_loaded, "device": "cpu"},
        }

    def _fetch_redis_context(
        self,
        customer_id: str,
        age_bucket_override: str | None = None,
    ) -> dict[str, Any]:
        ctx: dict[str, Any] = {
            "recent": [],
            "profile": {},
            "trending_15m": [],
            "age_pop": [],
            "cooc_by_recent": {},
            "age_bucket": age_bucket_override,
        }
        r = self._get_redis()
        if r is None:
            return ctx

        try:
            raw_recent = r.lrange(f"user:{customer_id}:recent", 0, 49) or []
            recent: list[str] = []
            for x in raw_recent:
                try:
                    recent.append(normalize_article_id(_decode_str(x)))
                except ValueError:
                    continue
            ctx["recent"] = recent

            raw_prof = r.hgetall(f"user:{customer_id}:profile") or {}
            profile = {_decode_str(k): _decode_str(v) for k, v in raw_prof.items()}
            ctx["profile"] = profile

            resolved_bucket = age_bucket_override or profile.get("age_bucket")
            if not resolved_bucket and profile.get("age"):
                resolved_bucket = age_to_bucket(profile.get("age"))
            ctx["age_bucket"] = resolved_bucket

            raw_trend = r.zrevrange("trend:15m", 0, 29) or []
            trending: list[str] = []
            for x in raw_trend:
                try:
                    trending.append(normalize_article_id(_decode_str(x)))
                except ValueError:
                    continue
            ctx["trending_15m"] = trending

            if resolved_bucket:
                raw_pop = r.lrange(f"pop:age:{resolved_bucket}", 0, 49) or []
                age_pop: list[str] = []
                for x in raw_pop:
                    try:
                        age_pop.append(normalize_article_id(_decode_str(x)))
                    except ValueError:
                        continue
                ctx["age_pop"] = age_pop

            cooc_by_recent: dict[str, list[str]] = {}
            seen_recent_unique: list[str] = []
            for aid in recent:
                if aid not in seen_recent_unique:
                    seen_recent_unique.append(aid)
                if len(seen_recent_unique) >= 5:
                    break
            for aid in seen_recent_unique:
                raw_cooc = r.zrevrange(f"item:{aid}:cooc_all", 0, 9) or []
                cooc_ids: list[str] = []
                for x in raw_cooc:
                    try:
                        cooc_ids.append(normalize_article_id(_decode_str(x)))
                    except ValueError:
                        continue
                if cooc_ids:
                    cooc_by_recent[aid] = cooc_ids
            ctx["cooc_by_recent"] = cooc_by_recent
        except Exception:
            pass

        return ctx

    def get_user_embedding(
        self,
        customer_id: str,
        age_bucket: str | None = None,
    ) -> tuple[np.ndarray | None, list[str], dict[str, Any]]:
        """Generate L2-normalized 64-d Two-Tower user embedding from live Redis session."""
        clean_cid = validate_customer_id(customer_id, allow_demo_id=True)
        ctx = self._fetch_redis_context(clean_cid, age_bucket_override=age_bucket)
        runner = self.get_two_tower_runner()
        if runner is None:
            return None, ctx["recent"], ctx["profile"]
        try:
            emb = runner.encode_user(
                recent_article_ids=ctx["recent"],
                catalog_store=self.catalog_store,
                age_bucket=ctx["age_bucket"],
            )
            return emb, ctx["recent"], ctx["profile"]
        except Exception:
            return None, ctx["recent"], ctx["profile"]

    def recommend(
        self,
        customer_id: str,
        top_k: int = 12,
        age_bucket: str | None = None,
        exclude_article_ids: set[str] | None = None,
        demote_article_ids: set[str] | None = None,
        demote_after_k: int = 6,
    ) -> RecommendationResponse:
        """Run full hybrid real-time retrieval (<= 120 candidates) + LightGBM L4 ranking."""
        t0 = time.perf_counter()
        clean_cid = validate_customer_id(customer_id, allow_demo_id=True)
        top_k = max(1, min(100, int(top_k)))
        excluded: set[str] = set()
        if exclude_article_ids:
            for raw_aid in exclude_article_ids:
                try:
                    excluded.add(normalize_article_id(raw_aid))
                except ValueError:
                    continue
        demoted: set[str] = set()
        if demote_article_ids:
            for raw_aid in demote_article_ids:
                try:
                    demoted.add(normalize_article_id(raw_aid))
                except ValueError:
                    continue
        demote_slots = max(0, int(demote_after_k))

        ctx = self._fetch_redis_context(clean_cid, age_bucket_override=age_bucket)
        recent_items: list[str] = ctx["recent"]
        profile: dict[str, Any] = ctx["profile"]
        resolved_bucket: str | None = ctx["age_bucket"]
        trending_list: list[str] = ctx["trending_15m"]
        trending_set: set[str] = set(trending_list)

        # 1. Compute real-time Two-Tower user embedding & Top-30 candidates (< 1 ms CPU)
        user_emb: np.ndarray | None = None
        tt_top_pairs: list[tuple[str, float]] = []
        runner = self.get_two_tower_runner()
        if runner is not None:
            try:
                user_emb = runner.encode_user(
                    recent_article_ids=recent_items,
                    catalog_store=self.catalog_store,
                    age_bucket=resolved_bucket,
                )
                if user_emb is not None and self.catalog_store.has_tt_embeddings:
                    tt_top_pairs = self.catalog_store.top_two_tower_items(user_emb, top_k=30)
            except Exception:
                user_emb = None
                tt_top_pairs = []

        # 2. Collect deduplicated candidate pool (up to 120) with per-source 1-based ranks
        source_ranks: dict[str, dict[str, int]] = {
            "repurchase": {},
            "cooc": {},
            "age_pop": {},
            "als": {},
            "twotower": {},
        }
        candidate_sources_map: dict[str, list[str]] = {}
        ordered_candidates: list[str] = []
        seen_cands: set[str] = set()

        def _add_candidate(aid: str, source_tag: str, rank_bucket: str | None = None, rank_val: int = 1) -> None:
            if self.catalog_store.is_loaded and self.catalog_store.get_item(aid) is None:
                return
            if rank_bucket and aid not in source_ranks[rank_bucket]:
                source_ranks[rank_bucket][aid] = int(rank_val)
            if aid not in seen_cands:
                if len(ordered_candidates) >= self.candidate_pool_size:
                    return
                seen_cands.add(aid)
                ordered_candidates.append(aid)
                candidate_sources_map[aid] = [source_tag]
            else:
                if source_tag not in candidate_sources_map[aid]:
                    candidate_sources_map[aid].append(source_tag)

        # Source A: Repurchase / Recent session (deduplicated, up to 25)
        rep_rank = 0
        for aid in recent_items:
            if aid not in source_ranks["repurchase"]:
                rep_rank += 1
                _add_candidate(aid, "repurchase", "repurchase", rep_rank)
                if rep_rank >= 25:
                    break

        # Source B: Co-occurrence from up to 5 recent items
        cooc_rank = 0
        for _recent_aid, cooc_ids in ctx["cooc_by_recent"].items():
            for aid in cooc_ids:
                if aid not in source_ranks["cooc"]:
                    cooc_rank += 1
                    _add_candidate(aid, "cooccurrence", "cooc", cooc_rank)

        # Source C: Two-Tower Real-time Neural Retrieval (Top-30)
        for idx, (aid, _sc) in enumerate(tt_top_pairs, start=1):
            _add_candidate(aid, "two_tower_realtime", "twotower", idx)

        # Source D: Real-time Trending 15m (Top-30)
        for idx, aid in enumerate(trending_list, start=1):
            _add_candidate(aid, "trending_15m", "age_pop", idx)

        # Source E: Age Popularity from Redis (Top-50)
        for idx, aid in enumerate(ctx["age_pop"], start=1):
            _add_candidate(aid, "age_popularity", "age_pop", idx)

        # Source F: Cold-Start / Catalog Popularity Fallback
        target_pool = max(top_k + len(excluded), 50)
        if len(ordered_candidates) < target_pool:
            for idx, aid in enumerate(self.catalog_store.get_top_popular(min(self.candidate_pool_size, target_pool)), start=1):
                _add_candidate(aid, "catalog_popular", "age_pop", idx)

        if not ordered_candidates:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return RecommendationResponse(
                customer_id=clean_cid,
                recent_session_items=recent_items[:15],
                recommendations=[],
                latency_ms=latency_ms,
            )

        # 3. Compute exact Two-Tower dot scores for all candidates in the pool
        tt_scores_map: dict[str, float] = {}
        if user_emb is not None and self.catalog_store.has_tt_embeddings:
            cand_tt_vecs = self.catalog_store.get_tt_vectors_batch(ordered_candidates)
            dots = cand_tt_vecs @ user_emb
            for aid, sc in zip(ordered_candidates, dots.tolist()):
                tt_scores_map[aid] = float(sc) if np.isfinite(sc) else 0.0
        else:
            for aid, sc in tt_top_pairs:
                tt_scores_map[aid] = float(sc)

        # 4. Build 24 FEATURE_COLUMNS and score with LightGBM L4
        feat_df = build_online_candidate_features(
            candidate_ids=ordered_candidates,
            catalog_store=self.catalog_store,
            recent_article_ids=recent_items,
            user_profile=profile,
            source_ranks=source_ranks,
            tt_scores=tt_scores_map,
        )

        ranker = self.get_lgbm_ranker()
        if ranker is not None:
            raw_scores = np.asarray(ranker.predict_scores(feat_df), dtype=np.float32).reshape(-1)
            ranker_tag = "LightGBM L4"
        else:
            # Clean deterministic fallback when SKIP_MODEL_LOAD=1 without injected ranker
            raw_scores = (
                feat_df["tt_score"].to_numpy(dtype=np.float32) * 0.5
                + np.log1p(feat_df["item_sales_4w"].to_numpy(dtype=np.float32)) * 0.1
                + (1.0 / np.maximum(1.0, feat_df["src_repurchase_rank"].to_numpy(dtype=np.float32)))
            ).astype(np.float32)
            ranker_tag = "Fallback Score"

        # Tag trending items and apply gentle tie-break boost for active 15m trending items
        final_scores = raw_scores.copy()
        for i, aid in enumerate(ordered_candidates):
            if aid in trending_set:
                if "trending_15m" not in candidate_sources_map[aid]:
                    candidate_sources_map[aid].append("trending_15m")
                final_scores[i] = float(final_scores[i]) + 0.02

        full_order = np.argsort(-final_scores, kind="mergesort").tolist()
        if excluded:
            full_order = [idx for idx in full_order if ordered_candidates[idx] not in excluded]

        if demoted and demote_slots > 0:
            lead_fresh: list[int] = []
            lead_set: set[int] = set()
            for idx in full_order:
                if ordered_candidates[idx] not in demoted:
                    lead_fresh.append(idx)
                    lead_set.add(idx)
                    if len(lead_fresh) >= demote_slots:
                        break
            remainder = [idx for idx in full_order if idx not in lead_set]
            ordered_indices = (lead_fresh + remainder)[:top_k]
        else:
            ordered_indices = full_order[:top_k]

        recommendations: list[ScoredProductItem] = []
        for idx in ordered_indices:
            aid = ordered_candidates[idx]
            srcs = candidate_sources_map.get(aid, [])
            tt_val = tt_scores_map.get(aid)
            if "trending_15m" in srcs:
                expl = f"Trending 15m + {ranker_tag} ({', '.join(srcs[:3])})"
            else:
                expl = f"{ranker_tag} ({', '.join(srcs[:3])})"
            recommendations.append(
                self.catalog_store.to_scored_item(
                    article_id=aid,
                    final_score=round(float(final_scores[idx]), 6),
                    personalization_score=round(float(tt_val), 6) if tt_val is not None else None,
                    candidate_sources=srcs,
                    explanation=expl,
                )
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RecommendationResponse(
            customer_id=clean_cid,
            recent_session_items=recent_items[:15],
            recommendations=recommendations,
            latency_ms=latency_ms,
        )

    def unload(self) -> None:
        if self._two_tower_runner is not None and hasattr(self._two_tower_runner, "unload"):
            self._two_tower_runner.unload()
        if self._redis_client is not None and not self._redis_injected:
            try:
                self._redis_client.close()
            except Exception:
                pass
            self._redis_client = None
