"""L3 Hybrid Ranker: Unified LightGBM LambdaRank model for both Offline Evaluation and Online Serving."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import get_model_config

FEATURE_COLUMNS: list[str] = [
    "src_repurchase_rank",
    "src_cooc_rank",
    "src_age_pop_rank",
    "src_als_rank",
    "src_twotower_rank",
    "src_count",
    "als_score",
    "tt_score",
    "visual_affinity_score",
    "user_item_purchase_cnt",
    "days_since_last_buy_item",
    "user_ptype_affinity",
    "user_colour_affinity",
    "price_diff_user_avg",
    "item_sales_1w",
    "item_sales_4w",
    "item_trend_ratio",
    "user_age",
    "user_total_tx_4w",
    "user_online_ratio",
    "product_type_no",
    "colour_group_code",
    "index_group_no",
    "garment_group_no",
]

CATEGORICAL_FEATURES: list[str] = [
    "product_type_no",
    "colour_group_code",
    "index_group_no",
    "garment_group_no",
]


def prepare_lgbm_query_frame(
    df: pd.DataFrame,
    drop_all_zero_groups: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Sort candidate DataFrame by `(target_week, customer_idx, article_id)` and compute LambdaRank group sizes.

    Fixes Finding A02:
    - A customer appearing in multiple target weeks (e.g. week 101 and week 102) represents two distinct
      ranking queries with different historical cutoffs and labels, and MUST NOT be merged into one group.
    - Enforces uniqueness of `(target_week, customer_idx, article_id)`.
    - Optionally drops all-zero label groups ONLY during training (`drop_all_zero_groups=True`), never during evaluation.
    """
    required_cols = {"customer_idx"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"DataFrame missing required columns: {required_cols - set(df.columns)}")

    work_df = df.copy()
    if "target_week" not in work_df.columns:
        work_df["target_week"] = 0

    sort_cols = ["target_week", "customer_idx"]
    if "article_id" in work_df.columns:
        dup_mask = work_df.duplicated(subset=["target_week", "customer_idx", "article_id"])
        if bool(dup_mask.any()):
            raise ValueError(
                "Duplicate candidate rows detected for the same (target_week, customer_idx, article_id)."
            )
        sort_cols.append("article_id")

    sorted_df = work_df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    if drop_all_zero_groups and "label" in sorted_df.columns:
        pos_sums = sorted_df.groupby(["target_week", "customer_idx"], sort=False)["label"].transform("sum")
        sorted_df = sorted_df.loc[pos_sums > 0].reset_index(drop=True)

    if len(sorted_df) == 0:
        return sorted_df, np.zeros(0, dtype=np.int32)

    groups = (
        sorted_df.groupby(["target_week", "customer_idx"], sort=False)
        .size()
        .to_numpy(dtype=np.int32)
    )
    if int(groups.sum()) != len(sorted_df):
        raise RuntimeError(
            f"Group size sum ({int(groups.sum())}) != number of candidate rows ({len(sorted_df)})."
        )
    return sorted_df, groups


class UnifiedLGBMRanker:
    """Single LightGBM LambdaRank model used identically in offline evaluation and FastAPI online serving."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.cfg: dict[str, Any] = get_model_config()["recsys"]["lightgbm"]
        self.model_path = Path(model_path) if model_path else None
        self.booster: Any = None
        self.best_iteration: int = 0
        self.feature_cols: list[str] = list(FEATURE_COLUMNS)

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        feature_cols: list[str] | None = None,
        drop_all_zero_train_groups: bool = False,
        params_override: dict[str, Any] | None = None,
        already_sorted: bool = False,
        val_drop_all_zero_for_early_stopping: bool = False,
    ) -> Any:
        """Train LightGBM LambdaRank (or Binary) grouped by `(target_week, customer_idx)`."""
        import lightgbm as lgb

        feats = list(feature_cols or FEATURE_COLUMNS)
        cat_cols = [c for c in CATEGORICAL_FEATURES if c in feats]

        merged_cfg = dict(self.cfg)
        if params_override:
            merged_cfg.update(params_override)

        objective = str(merged_cfg.get("objective", "lambdarank"))
        is_binary = objective == "binary"

        if already_sorted:
            train_sorted = train_df
            if drop_all_zero_train_groups and "label" in train_sorted.columns and not is_binary:
                pos_sums = train_sorted.groupby(["target_week", "customer_idx"], sort=False)[
                    "label"
                ].transform("sum")
                if bool((pos_sums == 0).any()):
                    train_sorted = train_sorted.loc[pos_sums > 0].reset_index(drop=True)
            if is_binary:
                train_groups = None
            else:
                train_groups = (
                    train_sorted.groupby(["target_week", "customer_idx"], sort=False)
                    .size()
                    .to_numpy(dtype=np.int32)
                )
                if int(train_groups.sum()) != len(train_sorted):
                    raise RuntimeError(
                        f"Group sum ({int(train_groups.sum())}) != rows ({len(train_sorted)})."
                    )

            val_sorted = val_df
            if val_drop_all_zero_for_early_stopping and "label" in val_sorted.columns and not is_binary:
                v_pos = val_sorted.groupby(["target_week", "customer_idx"], sort=False)[
                    "label"
                ].transform("sum")
                if bool((v_pos == 0).any()):
                    val_sorted = val_sorted.loc[v_pos > 0].reset_index(drop=True)
            if is_binary:
                val_groups = None
            else:
                val_groups = (
                    val_sorted.groupby(["target_week", "customer_idx"], sort=False)
                    .size()
                    .to_numpy(dtype=np.int32)
                )
                if int(val_groups.sum()) != len(val_sorted):
                    raise RuntimeError(
                        f"Val group sum ({int(val_groups.sum())}) != rows ({len(val_sorted)})."
                    )
        else:
            if is_binary:
                train_sorted = train_df
                val_sorted = val_df
                train_groups = None
                val_groups = None
            else:
                train_sorted, train_groups = prepare_lgbm_query_frame(
                    train_df, drop_all_zero_groups=drop_all_zero_train_groups
                )
                val_sorted, val_groups = prepare_lgbm_query_frame(
                    val_df, drop_all_zero_groups=val_drop_all_zero_for_early_stopping
                )

        dtrain = lgb.Dataset(
            train_sorted[feats],
            label=train_sorted["label"].to_numpy(),
            group=train_groups,
            categorical_feature=cat_cols,
            free_raw_data=True,
        )
        dval = lgb.Dataset(
            val_sorted[feats],
            label=val_sorted["label"].to_numpy(),
            group=val_groups,
            categorical_feature=cat_cols,
            reference=dtrain,
            free_raw_data=True,
        )

        params: dict[str, Any] = {
            "objective": objective,
            "boosting_type": str(merged_cfg.get("boosting_type", "gbdt")),
            "num_leaves": int(merged_cfg["num_leaves"]),
            "learning_rate": float(merged_cfg["learning_rate"]),
            "colsample_bytree": float(merged_cfg["colsample_bytree"]),
            "subsample": float(merged_cfg["subsample"]),
            "subsample_for_bin": int(merged_cfg.get("subsample_for_bin", 50000)),
            "min_child_samples": int(merged_cfg.get("min_child_samples", 50)),
            "random_state": int(merged_cfg["random_state"]),
            "n_jobs": int(merged_cfg["n_jobs"]),
            "verbose": -1,
        }
        if "reg_alpha" in merged_cfg:
            params["reg_alpha"] = float(merged_cfg["reg_alpha"])
        if "reg_lambda" in merged_cfg:
            params["reg_lambda"] = float(merged_cfg["reg_lambda"])

        if params["subsample"] < 1.0:
            params["subsample_freq"] = int(merged_cfg.get("subsample_freq", 1))

        if is_binary:
            raw_metric = merged_cfg.get("metric", "auc")
            params["metric"] = "auc" if raw_metric == "ndcg" else raw_metric
        else:
            params["metric"] = merged_cfg.get("metric", "ndcg")
            params["ndcg_eval_at"] = list(merged_cfg.get("ndcg_eval_at", [12]))
            params["lambdarank_truncation_level"] = int(
                merged_cfg.get("lambdarank_truncation_level", 12)
            )

        self.booster = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=int(merged_cfg["n_estimators"]),
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(int(merged_cfg["early_stopping_rounds"]), verbose=False)],
        )
        self.best_iteration = int(self.booster.best_iteration or 0)
        self.feature_cols = feats
        if self.model_path:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            self.booster.save_model(str(self.model_path))
        return self.booster

    def load(self) -> None:
        """Load saved LightGBM Booster into memory."""
        import lightgbm as lgb

        if not self.model_path or not self.model_path.exists():
            raise FileNotFoundError(f"LightGBM model file not found: {self.model_path}")
        self.booster = lgb.Booster(model_file=str(self.model_path))
        loaded_names = list(self.booster.feature_name() or [])
        if loaded_names:
            self.feature_cols = loaded_names

    def predict_scores(
        self, candidates_df: pd.DataFrame, feature_cols: list[str] | None = None
    ) -> np.ndarray:
        """Score a candidate DataFrame in < 5ms for online or offline ranking."""
        if self.booster is None:
            self.load()
        feats = list(feature_cols or self.feature_cols or FEATURE_COLUMNS)
        return np.asarray(self.booster.predict(candidates_df[feats]), dtype=np.float32)

    def predict_contrib(
        self, candidates_df: pd.DataFrame, feature_cols: list[str] | None = None
    ) -> np.ndarray:
        """Compute exact native TreeSHAP contributions `(N, len(feats) + 1)` (last column is bias)."""
        if self.booster is None:
            self.load()
        feats = list(feature_cols or self.feature_cols or FEATURE_COLUMNS)
        return np.asarray(
            self.booster.predict(candidates_df[feats], pred_contrib=True), dtype=np.float32
        )
