"""Smart Outfit Completion Service (`GET /api/v1/outfit/{article_id}`).

Enforces cross-category pairing using `configs/class_mapping.yaml` (`outfit_complementary_groups`),
Redis `item:{article_id}:cooc_outfit` co-purchase signals, Two-Tower/Qdrant similarity fallback,
and category diversity capping (at most 2 products per complementary `detector_class`).
"""

from __future__ import annotations

from collections import Counter
import os
from typing import Any

from src.contracts.schemas import ScoredProductItem
from src.utils.config import get_class_mapping_config
from src.utils.id_utils import normalize_article_id


def _decode_str(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


class OutfitService:
    """Cross-category Complete-the-Look recommendation engine."""

    def __init__(
        self,
        catalog_store: Any,
        redis_client: Any | None = None,
        qdrant_store: Any | None = None,
        max_per_class: int = 2,
        enable_lazy_redis: bool = True,
    ) -> None:
        self.catalog_store = catalog_store
        self._redis_client = redis_client
        self._redis_injected = redis_client is not None
        self.qdrant_store = qdrant_store
        self.max_per_class = max(1, int(max_per_class))
        self.enable_lazy_redis = bool(enable_lazy_redis)

        class_cfg = get_class_mapping_config()
        self.complementary_groups: dict[str, list[str]] = {
            str(k): [str(x) for x in v]
            for k, v in dict(class_cfg.get("outfit_complementary_groups", {})).items()
        }
        self.all_fashion12: list[str] = [
            str(v) for _, v in sorted((int(k), v) for k, v in class_cfg.get("detector_classes", {}).items())
        ]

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

    def get_allowed_classes(self, source_class: str) -> list[str]:
        """Return complementary classes strictly excluding `source_class`."""
        src = str(source_class or "other").strip()
        configured = self.complementary_groups.get(src)
        if configured:
            allowed = [c for c in configured if c != src]
        else:
            allowed = [c for c in self.all_fashion12 if c != src]
        return allowed

    def recommend_outfit(self, article_id: str | int, top_k: int = 6) -> list[ScoredProductItem]:
        """Return up to `top_k` cross-category outfit complements for `article_id`."""
        norm_aid = normalize_article_id(article_id)
        top_k = max(1, min(20, int(top_k)))

        seed_item = self.catalog_store.get_item(norm_aid)
        if seed_item is None:
            raise LookupError(f"Article '{norm_aid}' not found in catalog.")

        seed_class = str(seed_item.get("detector_class", "other"))
        seed_name = str(seed_item.get("prod_name") or seed_item.get("product_type_name") or norm_aid)
        allowed_list = self.get_allowed_classes(seed_class)
        allowed_set = set(allowed_list)

        chosen: list[ScoredProductItem] = []
        chosen_ids: set[str] = {norm_aid}
        class_counts: Counter[str] = Counter()

        def _try_append(
            cand_aid: str,
            score: float,
            source_tag: str,
            reason: str,
            enforce_cap: bool = True,
        ) -> bool:
            if len(chosen) >= top_k or cand_aid in chosen_ids:
                return False
            cand_item = self.catalog_store.get_item(cand_aid)
            if cand_item is None:
                return False
            cand_class = str(cand_item.get("detector_class", "other"))
            if cand_class == seed_class or cand_class not in allowed_set:
                return False
            if enforce_cap and class_counts[cand_class] >= self.max_per_class:
                return False

            chosen_ids.add(cand_aid)
            class_counts[cand_class] += 1
            chosen.append(
                self.catalog_store.to_scored_item(
                    article_id=cand_aid,
                    final_score=round(float(score), 6),
                    candidate_sources=[source_tag],
                    explanation=f"Phối cùng {seed_name} ({seed_class}) -> nhóm {cand_class} ({reason})",
                )
            )
            return True

        # 1. Primary source: Redis `item:{article_id}:cooc_outfit`
        r = self._get_redis()
        if r is not None:
            try:
                raw_cooc = r.zrevrange(f"item:{norm_aid}:cooc_outfit", 0, 29, withscores=True) or []
                for raw_id, raw_sc in raw_cooc:
                    try:
                        c_aid = normalize_article_id(_decode_str(raw_id))
                    except ValueError:
                        continue
                    _try_append(c_aid, float(raw_sc), "cooc_outfit", "co-purchase", enforce_cap=True)
                    if len(chosen) >= top_k:
                        return chosen
            except Exception:
                pass

        # 2. Secondary source: Two-Tower embedding compatibility across allowed classes
        if len(chosen) < top_k and self.catalog_store.has_tt_embeddings:
            seed_tt = self.catalog_store.get_tt_vector(norm_aid)
            if seed_tt is not None:
                tt_cands = self.catalog_store.top_two_tower_items(
                    user_emb=seed_tt,
                    top_k=max(top_k * 8, 40),
                    allowed_classes=allowed_set,
                    exclude_ids=chosen_ids,
                )
                for c_aid, sc in tt_cands:
                    _try_append(c_aid, sc, "outfit_rule_fallback", "two-tower style match", enforce_cap=True)
                    if len(chosen) >= top_k:
                        return chosen

        # 3. Tertiary source: Round-robin popular items across each complementary detector_class
        if len(chosen) < top_k:
            per_class_pools = {
                cls: self.catalog_store.get_top_popular(top_k=max(10, top_k * 2), detector_class=cls)
                for cls in allowed_list
            }
            for round_idx in range(self.max_per_class + 2):
                progressed = False
                for cls in allowed_list:
                    pool = per_class_pools.get(cls, [])
                    for rank_idx, c_aid in enumerate(pool):
                        if c_aid in chosen_ids:
                            continue
                        item_rec = self.catalog_store.get_item(c_aid) or {}
                        pop_score = float(item_rec.get("item_sales_4w", 0)) / 1000.0 + (
                            1.0 / (rank_idx + 1.0)
                        )
                        if _try_append(
                            c_aid,
                            pop_score,
                            "outfit_rule_fallback",
                            "complementary popular",
                            enforce_cap=(round_idx < self.max_per_class),
                        ):
                            progressed = True
                            break
                    if len(chosen) >= top_k:
                        return chosen
                if not progressed:
                    break

        return chosen

    def close(self) -> None:
        if self._redis_client is not None and not self._redis_injected:
            try:
                self._redis_client.close()
            except Exception:
                pass
            self._redis_client = None
