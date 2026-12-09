"""In-memory catalog & Two-Tower item embedding store for low-latency FastAPI Serving (< 45 MB RAM).

Loads `data/lakehouse/gold/item_features_latest.parquet` (105,542 x 17) and
`data/lakehouse/gold/twotower_item_embeddings.parquet` (105,542 x 64d float32) once at startup
and provides O(1) lookups, vectorized Two-Tower dot-product retrieval, and storefront product search.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.contracts.schemas import VALID_DETECTOR_CLASSES, ScoredProductItem
from src.utils.config import PROJECT_ROOT, get_paths_config
from src.utils.id_utils import normalize_article_id

ITEM_FEATURE_COLUMNS: tuple[str, ...] = (
    "article_id",
    "prod_name",
    "product_type_no",
    "product_type_name",
    "colour_group_code",
    "colour_group_name",
    "graphical_appearance_name",
    "index_group_no",
    "index_group_name",
    "garment_group_no",
    "detector_class",
    "detail_desc",
    "image_rel_path",
    "item_price",
    "item_sales_1w",
    "item_sales_4w",
    "item_trend_ratio",
)


def _resolve_repo_path(path_value: str | Path) -> Path:
    p = Path(path_value)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _safe_detector_class(raw: Any) -> str:
    val = str(raw or "").strip()
    return val if val in VALID_DETECTOR_CLASSES else "other"


class CatalogMemoryStore:
    """Fast O(1) in-memory catalog store backed by Gold Parquet snapshots."""

    def __init__(
        self,
        item_features_path: str | Path | None = None,
        twotower_embeddings_path: str | Path | None = None,
    ) -> None:
        paths = get_paths_config()["lakehouse"]["gold"]
        self.item_features_path = _resolve_repo_path(
            item_features_path or paths["item_features_latest"]
        )
        self.twotower_embeddings_path = _resolve_repo_path(
            twotower_embeddings_path or paths["twotower_item_embeddings"]
        )

        self._items_by_id: dict[str, dict[str, Any]] = {}
        self._article_ids: list[str] = []
        self._id_to_row: dict[str, int] = {}
        self._df: pd.DataFrame = pd.DataFrame(columns=list(ITEM_FEATURE_COLUMNS))

        self.tt_matrix: np.ndarray = np.empty((0, 64), dtype=np.float32)
        self._tt_article_ids: list[str] = []
        self._tt_id_to_row: dict[str, int] = {}
        self._tt_classes: list[str] = []

        self._popular_ids: list[str] = []
        self._popular_by_class: dict[str, list[str]] = {}
        self._filter_options: dict[str, list[str]] = {
            "detector_classes": [],
            "colours": [],
            "index_groups": [],
        }
        self._loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and len(self._items_by_id) > 0

    @property
    def num_items(self) -> int:
        return len(self._items_by_id)

    @property
    def has_tt_embeddings(self) -> bool:
        return self.tt_matrix.ndim == 2 and self.tt_matrix.shape[0] > 0

    def load(self) -> "CatalogMemoryStore":
        """Load item_features_latest.parquet and twotower_item_embeddings.parquet into memory."""
        if not self.item_features_path.exists():
            raise FileNotFoundError(
                f"Catalog snapshot not found: {self.item_features_path}"
            )
        items_df = pd.read_parquet(self.item_features_path)

        tt_ids: list[str] | None = None
        tt_mat: np.ndarray | None = None
        if self.twotower_embeddings_path.exists():
            import pyarrow.parquet as pq

            tbl = pq.read_table(
                self.twotower_embeddings_path,
                columns=["article_id", "two_tower_emb"],
            )
            tt_ids = [normalize_article_id(aid) for aid in tbl["article_id"].to_pylist()]
            emb_col = tbl["two_tower_emb"].combine_chunks()
            if hasattr(emb_col, "values"):
                flat = emb_col.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                dim = len(flat) // max(1, len(tt_ids))
                tt_mat = np.ascontiguousarray(flat.reshape(len(tt_ids), dim), dtype=np.float32)
            else:
                tt_mat = np.asarray(tbl["two_tower_emb"].to_pylist(), dtype=np.float32)

        return self.load_from_memory(items_df=items_df, tt_article_ids=tt_ids, tt_matrix=tt_mat)

    def load_from_memory(
        self,
        items_df: pd.DataFrame,
        tt_article_ids: Sequence[str] | None = None,
        tt_matrix: np.ndarray | None = None,
    ) -> "CatalogMemoryStore":
        """Populate store from in-memory DataFrame and optional Two-Tower matrix (also used by tests)."""
        df = items_df.copy()
        if "article_id" not in df.columns:
            raise ValueError("items_df must contain 'article_id' column.")

        df["article_id"] = [normalize_article_id(v) for v in df["article_id"].tolist()]
        str_defaults = {
            "prod_name": "",
            "product_type_name": "",
            "colour_group_name": "",
            "graphical_appearance_name": "",
            "index_group_name": "",
            "detector_class": "other",
            "detail_desc": "",
            "image_rel_path": "",
        }
        int_defaults = {
            "product_type_no": 0,
            "colour_group_code": 0,
            "index_group_no": 0,
            "garment_group_no": 0,
            "item_sales_1w": 0,
            "item_sales_4w": 0,
        }
        float_defaults = {
            "item_price": 0.0,
            "item_trend_ratio": 0.0,
        }
        for col, default in str_defaults.items():
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = df[col].fillna(default).astype(str)
        df["detector_class"] = [_safe_detector_class(v) for v in df["detector_class"].tolist()]

        for col, default in int_defaults.items():
            if col not in df.columns:
                df[col] = default
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default).astype(np.int32)

        for col, default in float_defaults.items():
            if col not in df.columns:
                df[col] = default
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default).astype(np.float32)

        df = df.drop_duplicates(subset=["article_id"], keep="first").reset_index(drop=True)

        items_by_id: dict[str, dict[str, Any]] = {}
        article_ids: list[str] = []
        id_to_row: dict[str, int] = {}

        records = df[list(ITEM_FEATURE_COLUMNS)].to_dict(orient="records")
        for idx, rec in enumerate(records):
            aid = str(rec["article_id"])
            rec["item_price"] = max(0.0, float(rec["item_price"]))
            rec["price"] = rec["item_price"]
            rec["item_sales_1w"] = int(rec["item_sales_1w"])
            rec["item_sales_4w"] = int(rec["item_sales_4w"])
            rec["item_trend_ratio"] = float(rec["item_trend_ratio"])
            rec["product_type_no"] = int(rec["product_type_no"])
            rec["colour_group_code"] = int(rec["colour_group_code"])
            rec["index_group_no"] = int(rec["index_group_no"])
            rec["garment_group_no"] = int(rec["garment_group_no"])
            items_by_id[aid] = rec
            article_ids.append(aid)
            id_to_row[aid] = idx

        self._df = df
        self._items_by_id = items_by_id
        self._article_ids = article_ids
        self._id_to_row = id_to_row

        # Precompute popularity rankings globally and per detector_class
        pop_df = df.sort_values(
            by=["item_sales_4w", "item_sales_1w", "article_id"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        self._popular_ids = pop_df["article_id"].tolist()
        pop_by_class: dict[str, list[str]] = {}
        for aid, det_cls in zip(
            pop_df["article_id"].tolist(), pop_df["detector_class"].tolist()
        ):
            pop_by_class.setdefault(det_cls, []).append(aid)
        self._popular_by_class = pop_by_class

        det_classes = sorted(
            {c for c in df["detector_class"].unique().tolist() if c and c != "other"}
        )
        if "other" in df["detector_class"].values:
            det_classes.append("other")
        colours = sorted({c for c in df["colour_group_name"].unique().tolist() if c})
        index_groups = sorted({g for g in df["index_group_name"].unique().tolist() if g})
        self._filter_options = {
            "detector_classes": det_classes,
            "colours": colours,
            "index_groups": index_groups,
        }

        if tt_article_ids is not None and tt_matrix is not None and len(tt_article_ids) > 0:
            norm_tt_ids = [normalize_article_id(v) for v in tt_article_ids]
            mat = np.ascontiguousarray(np.asarray(tt_matrix, dtype=np.float32))
            if mat.ndim != 2 or mat.shape[0] != len(norm_tt_ids):
                raise ValueError(
                    f"tt_matrix shape {mat.shape} does not match len(tt_article_ids)={len(norm_tt_ids)}."
                )
            self.tt_matrix = mat
            self._tt_article_ids = norm_tt_ids
            self._tt_id_to_row = {aid: i for i, aid in enumerate(norm_tt_ids)}
            self._tt_classes = [
                self._items_by_id.get(aid, {}).get("detector_class", "other")
                for aid in norm_tt_ids
            ]
        else:
            self.tt_matrix = np.empty((0, 64), dtype=np.float32)
            self._tt_article_ids = []
            self._tt_id_to_row = {}
            self._tt_classes = []

        self._loaded = True
        return self

    def get_item(self, article_id: str | int) -> dict[str, Any] | None:
        """O(1) lookup for product metadata and latest item features."""
        try:
            aid = normalize_article_id(article_id)
        except ValueError:
            return None
        return self._items_by_id.get(aid)

    def get_tt_vector(self, article_id: str | int) -> np.ndarray | None:
        """O(1) lookup for a single 64-d Two-Tower item embedding."""
        if not self.has_tt_embeddings:
            return None
        try:
            aid = normalize_article_id(article_id)
        except ValueError:
            return None
        row = self._tt_id_to_row.get(aid)
        if row is None:
            return None
        return self.tt_matrix[row]

    def get_tt_vectors_batch(self, article_ids: Sequence[str | int]) -> np.ndarray:
        """Return `(len(article_ids), D)` float32 matrix of Two-Tower item vectors (zeros for missing)."""
        dim = int(self.tt_matrix.shape[1]) if self.tt_matrix.ndim == 2 and self.tt_matrix.shape[1] > 0 else 64
        n = len(article_ids)
        out = np.zeros((n, dim), dtype=np.float32)
        if not self.has_tt_embeddings or n == 0:
            return out
        for i, raw_aid in enumerate(article_ids):
            try:
                aid = normalize_article_id(raw_aid)
            except ValueError:
                continue
            row = self._tt_id_to_row.get(aid)
            if row is not None:
                out[i] = self.tt_matrix[row]
        return out

    def top_two_tower_items(
        self,
        user_emb: np.ndarray,
        top_k: int = 30,
        allowed_classes: set[str] | None = None,
        exclude_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Retrieve Top-K `(article_id, dot_score)` items via vectorized matrix multiply (< 1 ms CPU)."""
        if not self.has_tt_embeddings or top_k <= 0:
            return []
        u = np.asarray(user_emb, dtype=np.float32).reshape(-1)
        if u.shape[0] != self.tt_matrix.shape[1]:
            return []
        scores = self.tt_matrix @ u
        n_total = len(scores)
        if n_total == 0:
            return []

        if allowed_classes is not None:
            mask = np.fromiter(
                (cls in allowed_classes for cls in self._tt_classes),
                dtype=bool,
                count=n_total,
            )
            scores = np.where(mask, scores, -np.inf)

        if exclude_ids:
            for ex in exclude_ids:
                row = self._tt_id_to_row.get(ex)
                if row is not None:
                    scores[row] = -np.inf

        valid_count = int(np.isfinite(scores).sum())
        if valid_count == 0:
            return []

        k = min(int(top_k), valid_count)
        if k < n_total:
            part_idx = np.argpartition(-scores, k - 1)[:k]
            order = part_idx[np.argsort(-scores[part_idx], kind="mergesort")]
        else:
            order = np.argsort(-scores, kind="mergesort")[:k]

        return [(self._tt_article_ids[int(i)], float(scores[int(i)])) for i in order]

    def get_top_popular(
        self,
        top_k: int = 50,
        detector_class: str | None = None,
    ) -> list[str]:
        """Return Top-K popular `article_id`s globally or within a specific `detector_class`."""
        if top_k <= 0:
            return []
        if detector_class:
            return list(self._popular_by_class.get(detector_class.strip(), [])[: int(top_k)])
        return list(self._popular_ids[: int(top_k)])

    def get_filter_options(self) -> dict[str, list[str]]:
        """Return distinct `detector_classes`, `colours`, and `index_groups` for storefront filters."""
        return {
            "detector_classes": list(self._filter_options["detector_classes"]),
            "colours": list(self._filter_options["colours"]),
            "index_groups": list(self._filter_options.get("index_groups", [])),
        }

    def search_products(
        self,
        page: int = 1,
        page_size: int = 24,
        detector_class: str | None = None,
        colour_group_name: str | None = None,
        index_group_name: str | None = None,
        search: str | None = None,
        sort_by: str = "popular",
    ) -> dict[str, Any]:
        """Paginated catalog search & filter endpoint helper for `GET /api/v1/products`."""
        page = max(1, int(page))
        page_size = max(1, min(100, int(page_size)))

        if self._df.empty:
            return {
                "items": [],
                "total": 0,
                "page": page,
                "page_size": page_size,
                "filters": self.get_filter_options(),
            }

        mask = np.ones(len(self._df), dtype=bool)
        if detector_class and detector_class.strip():
            mask &= (self._df["detector_class"].to_numpy() == detector_class.strip())
        if colour_group_name and colour_group_name.strip():
            mask &= (self._df["colour_group_name"].to_numpy() == colour_group_name.strip())
        if index_group_name and index_group_name.strip():
            mask &= (self._df["index_group_name"].to_numpy() == index_group_name.strip())
        if search and search.strip():
            q = search.strip().lower()
            name_m = self._df["prod_name"].str.lower().str.contains(q, regex=False).to_numpy()
            type_m = self._df["product_type_name"].str.lower().str.contains(q, regex=False).to_numpy()
            desc_m = self._df["detail_desc"].str.lower().str.contains(q, regex=False).to_numpy()
            id_m = self._df["article_id"].str.contains(q, regex=False).to_numpy()
            mask &= (name_m | type_m | desc_m | id_m)

        filtered = self._df.loc[mask]
        total = int(len(filtered))

        sort_key = (sort_by or "popular").strip().lower()
        if sort_key == "trending":
            sorted_df = filtered.sort_values(
                by=["item_trend_ratio", "item_sales_1w", "article_id"],
                ascending=[False, False, True],
                kind="mergesort",
            )
        elif sort_key == "price_asc":
            sorted_df = filtered.sort_values(
                by=["item_price", "article_id"],
                ascending=[True, True],
                kind="mergesort",
            )
        elif sort_key == "price_desc":
            sorted_df = filtered.sort_values(
                by=["item_price", "article_id"],
                ascending=[False, True],
                kind="mergesort",
            )
        else:
            sorted_df = filtered.sort_values(
                by=["item_sales_4w", "item_sales_1w", "article_id"],
                ascending=[False, False, True],
                kind="mergesort",
            )

        start = (page - 1) * page_size
        end = start + page_size
        page_df = sorted_df.iloc[start:end]

        items: list[dict[str, Any]] = []
        for rec in page_df[list(ITEM_FEATURE_COLUMNS)].to_dict(orient="records"):
            price_val = max(0.0, float(rec["item_price"]))
            s1w = int(rec["item_sales_1w"])
            s4w = int(rec["item_sales_4w"])
            trend = float(rec["item_trend_ratio"])
            items.append(
                {
                    "article_id": str(rec["article_id"]),
                    "prod_name": str(rec["prod_name"]),
                    "product_type_name": str(rec["product_type_name"]),
                    "colour_group_name": str(rec["colour_group_name"]),
                    "graphical_appearance_name": str(rec["graphical_appearance_name"]),
                    "index_group_name": str(rec["index_group_name"]),
                    "detector_class": _safe_detector_class(rec["detector_class"]),
                    "price": round(price_val, 6),
                    "image_rel_path": str(rec["image_rel_path"]),
                    "detail_desc": str(rec["detail_desc"]),
                    "item_sales_1w": s1w,
                    "item_sales_4w": s4w,
                    "item_trend_ratio": round(trend, 4),
                    "final_score": round(float(s4w if sort_key == "popular" else trend), 4),
                    "visual_similarity": None,
                    "personalization_score": None,
                    "metric_similarity": None,
                    "candidate_sources": ["catalog"],
                    "explanation": "",
                }
            )

        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "filters": self.get_filter_options(),
        }

    def get_product_detail(self, article_id: str | int) -> dict[str, Any] | None:
        """Return full 17-column product detail dict for `GET /api/v1/products/{article_id}`."""
        rec = self.get_item(article_id)
        if rec is None:
            return None
        price_val = max(0.0, float(rec["item_price"]))
        return {
            "article_id": str(rec["article_id"]),
            "prod_name": str(rec["prod_name"]),
            "product_type_no": int(rec["product_type_no"]),
            "product_type_name": str(rec["product_type_name"]),
            "colour_group_code": int(rec["colour_group_code"]),
            "colour_group_name": str(rec["colour_group_name"]),
            "graphical_appearance_name": str(rec["graphical_appearance_name"]),
            "index_group_no": int(rec["index_group_no"]),
            "index_group_name": str(rec["index_group_name"]),
            "garment_group_no": int(rec["garment_group_no"]),
            "detector_class": _safe_detector_class(rec["detector_class"]),
            "detail_desc": str(rec["detail_desc"]),
            "image_rel_path": str(rec["image_rel_path"]),
            "price": round(price_val, 6),
            "item_price": round(price_val, 6),
            "item_sales_1w": int(rec["item_sales_1w"]),
            "item_sales_4w": int(rec["item_sales_4w"]),
            "item_trend_ratio": round(float(rec["item_trend_ratio"]), 4),
        }

    def to_scored_item(
        self,
        article_id: str | int,
        final_score: float,
        visual_similarity: float | None = None,
        personalization_score: float | None = None,
        metric_similarity: float | None = None,
        candidate_sources: list[str] | None = None,
        explanation: str = "",
    ) -> ScoredProductItem:
        """Construct a validated `ScoredProductItem` from catalog metadata."""
        norm_aid = normalize_article_id(article_id)
        rec: Mapping[str, Any] = self._items_by_id.get(norm_aid, {})
        price_val = max(0.0, float(rec.get("item_price", 0.0)))
        return ScoredProductItem(
            article_id=norm_aid,
            prod_name=str(rec.get("prod_name", "")),
            product_type_name=str(rec.get("product_type_name", "")),
            colour_group_name=str(rec.get("colour_group_name", "")),
            detector_class=_safe_detector_class(rec.get("detector_class", "other")),
            price=price_val,
            image_rel_path=str(rec.get("image_rel_path", "")),
            final_score=float(final_score),
            visual_similarity=float(visual_similarity) if visual_similarity is not None else None,
            personalization_score=(
                float(personalization_score) if personalization_score is not None else None
            ),
            metric_similarity=float(metric_similarity) if metric_similarity is not None else None,
            candidate_sources=list(candidate_sources or []),
            explanation=str(explanation),
            graphical_appearance_name=str(rec.get("graphical_appearance_name", "")),
            index_group_name=str(rec.get("index_group_name", "")),
        )
