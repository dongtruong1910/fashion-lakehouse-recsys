"""TASK-REC-04: Train Unified LightGBM LambdaRank (L3), RQ1 Visual Ablation, TreeSHAP & GATE-REC-1.

Strictly enforces:
- Train ONLY on target_weeks [100, 101, 102] (drop all-zero query groups for LambdaRank RAM safety).
- Model selection ONLY on Dev Week 103 (72,019 active users).
- Final Test Week 104 (68,984 active users) evaluated ONCE after locking the winning model.
- Ground truth ALWAYS loaded directly from `silver/transactions` (never from `candidate_features[label==1]`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd

repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.metrics.recsys_metrics import map_at_k, recall_at_k
from src.recsys.build_candidate_features import read_delta_active_parquet
from src.recsys.lgbm_ranker import FEATURE_COLUMNS, UnifiedLGBMRanker
from src.utils.config import get_model_config, get_paths_config
from src.utils.id_utils import normalize_article_id
from src.utils.seed import seed_everything


def resolve_lgbm_paths(
    paths: dict[str, Any],
    smoke_test: bool = False,
    output_override: str | None = None,
    model_override: str | None = None,
    shap_override: str | None = None,
) -> dict[str, Path]:
    """Resolve production vs isolated smoke-test artifact paths (Finding A03)."""
    prod_report = Path(paths["reports"]["tables_dir"]) / "recsys_lgbm_eval.json"
    prod_model = Path(paths["models"]["lgbm_ranker"])
    prod_shap = Path(paths["reports"]["figures_dir"]) / "lgbm_shap_summary.png"

    base_io = {
        "candidate_features_dir": Path(paths["lakehouse"]["gold"]["candidate_features"]),
        "silver_transactions": Path(paths["lakehouse"]["silver"]["transactions"]),
        "baselines_report": Path(paths["reports"]["tables_dir"]) / "recsys_baselines_val.json",
        "als_report": Path(paths["reports"]["tables_dir"]) / "recsys_als_eval.json",
    }

    if not smoke_test:
        return {
            **base_io,
            "report": Path(output_override) if output_override else prod_report,
            "model": Path(model_override) if model_override else prod_model,
            "shap_fig": Path(shap_override) if shap_override else prod_shap,
        }

    smoke_base = Path(paths["lakehouse"].get("smoke_base_dir", "data/lakehouse_smoke"))
    out_report = Path(output_override) if output_override else (smoke_base / "reports" / "recsys_lgbm_eval_smoke.json")
    out_model = Path(model_override) if model_override else (smoke_base / "models" / "lgbm_ranker_smoke.txt")
    out_shap = Path(shap_override) if shap_override else (smoke_base / "reports" / "lgbm_shap_summary_smoke.png")

    if out_report.resolve() == prod_report.resolve():
        raise ValueError(f"Safety violation (A03): smoke report cannot overwrite '{prod_report}'.")
    if out_model.resolve() == prod_model.resolve():
        raise ValueError(f"Safety violation (A03): smoke model cannot overwrite '{prod_model}'.")
    if out_shap.resolve() == prod_shap.resolve():
        raise ValueError(f"Safety violation (A03): smoke SHAP figure cannot overwrite '{prod_shap}'.")

    return {
        **base_io,
        "report": out_report,
        "model": out_model,
        "shap_fig": out_shap,
    }


def get_visual_ablation_feature_cols(
    base_cols: Sequence[str] | None = None,
) -> list[str]:
    """Return the 23-feature subset excluding `visual_affinity_score` for RQ1 ablation."""
    cols = list(base_cols or FEATURE_COLUMNS)
    return [c for c in cols if c != "visual_affinity_score"]


def evaluate_gate_rec1(
    dev_lgbm_map12: float,
    dev_l1_map12: float,
    test_lgbm_map12: float,
    test_l1_map12: float,
    min_dev_gain: float = 0.0010,
) -> dict[str, Any]:
    """Evaluate `GATE-REC-1`: L3 LightGBM must beat best L1 heuristic clearly on Dev & Test."""
    delta_dev = round(float(dev_lgbm_map12) - float(dev_l1_map12), 6)
    delta_test = round(float(test_lgbm_map12) - float(test_l1_map12), 6)
    passed = bool(delta_dev >= float(min_dev_gain) and delta_test > 0.0)
    return {
        "dev_lgbm_map_at_12": round(float(dev_lgbm_map12), 6),
        "dev_l1_hybrid_map_at_12": round(float(dev_l1_map12), 6),
        "delta_dev_vs_l1": delta_dev,
        "test_lgbm_map_at_12": round(float(test_lgbm_map12), 6),
        "test_l1_hybrid_map_at_12": round(float(test_l1_map12), 6),
        "delta_test_vs_l1": delta_test,
        "min_dev_gain_threshold": float(min_dev_gain),
        "status": "PASS" if passed else "FAIL",
        "decision_state": "READY_FOR_LEAD_DECISION",
    }


def _load_full_ground_truth(
    silver_tx_dir: Path,
    week_num: int,
    allowed_users: set[int] | None = None,
) -> dict[int, list[str]]:
    """Load exact ground-truth purchases from `silver/transactions` (never from candidate `label==1`)."""
    tx_df = read_delta_active_parquet(
        silver_tx_dir,
        partition_filter={"week_num": int(week_num)},
        columns=["customer_idx", "article_id"],
    )
    gt: dict[int, set[str]] = defaultdict(set)
    for uid, aid in zip(tx_df["customer_idx"].to_numpy(dtype=np.int32), tx_df["article_id"].astype(str)):
        uid_int = int(uid)
        if allowed_users is not None and uid_int not in allowed_users:
            continue
        gt[uid_int].add(normalize_article_id(aid))
    return {uid: sorted(items) for uid, items in gt.items()}


def evaluate_ranked_predictions(
    eval_df: pd.DataFrame,
    scores: np.ndarray,
    ground_truth: dict[int, Sequence[str]],
    k: int = 12,
    cand_k: int = 100,
) -> dict[str, Any]:
    """Rank candidates per user by descending `scores` and evaluate against FULL `ground_truth`."""
    if len(eval_df) != len(scores):
        raise ValueError(f"Row mismatch: eval_df={len(eval_df)}, scores={len(scores)}.")

    rank_frame = pd.DataFrame(
        {
            "customer_idx": eval_df["customer_idx"].to_numpy(dtype=np.int32),
            "article_id": eval_df["article_id"].astype(str).to_numpy(),
            "neg_score": -np.asarray(scores, dtype=np.float64),
        }
    )
    rank_frame = rank_frame.sort_values(
        ["customer_idx", "neg_score", "article_id"], kind="mergesort"
    )

    uids = rank_frame["customer_idx"].to_numpy(dtype=np.int32)
    aids = rank_frame["article_id"].to_numpy()
    split_idx = np.flatnonzero(np.diff(uids)) + 1
    starts = np.concatenate(([0], split_idx))
    ends = np.concatenate((split_idx, [len(uids)]))

    preds_top_k: dict[int, list[str]] = {}
    cands_all: dict[int, list[str]] = {}
    for s, e in zip(starts, ends):
        uid = int(uids[s])
        user_aids = aids[s:e].tolist()
        preds_top_k[uid] = user_aids[:k]
        cands_all[uid] = user_aids[:cand_k]

    all_users = sorted(ground_truth.keys())
    m12 = map_at_k(ground_truth, preds_top_k, k=k)
    r12 = sum(recall_at_k(ground_truth[u], preds_top_k.get(u, []), k=k) for u in all_users) / float(
        max(1, len(all_users))
    )
    cr_pool = sum(recall_at_k(ground_truth[u], cands_all.get(u, []), k=cand_k) for u in all_users) / float(
        max(1, len(all_users))
    )

    if r12 > cr_pool + 1e-6 or m12 > cr_pool + 1e-6:
        raise RuntimeError(
            f"Metric integrity failure: MAP@12={m12:.6f}, Recall@12={r12:.6f} exceeded CandRecall@{cand_k}={cr_pool:.6f}."
        )

    # Warm (has >=1 16w history signal) vs Cold/Dormant (no 16w history) segmentation
    seg_metrics: dict[str, Any] = {}
    if {"src_repurchase_rank", "src_als_rank", "visual_affinity_score"}.issubset(eval_df.columns):
        has_hist_row = (
            (eval_df["src_repurchase_rank"].to_numpy() < 999)
            | (eval_df["src_als_rank"].to_numpy() < 999)
            | (eval_df["visual_affinity_score"].to_numpy() > 0.0)
        )
        u_eval = eval_df["customer_idx"].to_numpy(dtype=np.int32)
        warm_users: set[int] = set(int(u) for u in u_eval[has_hist_row])
        cold_users = [u for u in all_users if u not in warm_users]
        warm_eval = [u for u in all_users if u in warm_users]

        for seg_name, seg_list in (
            ("warm_16w_users", warm_eval),
            ("cold_dormant_16w_users", cold_users),
        ):
            if seg_list:
                gt_seg = {u: ground_truth[u] for u in seg_list}
                seg_m12 = map_at_k(gt_seg, preds_top_k, k=k)
                seg_r12 = sum(
                    recall_at_k(gt_seg[u], preds_top_k.get(u, []), k=k) for u in seg_list
                ) / float(len(seg_list))
                seg_metrics[seg_name] = {
                    "num_users": len(seg_list),
                    "map_at_12": round(float(seg_m12), 6),
                    "recall_at_12": round(float(seg_r12), 6),
                }

    return {
        "num_eval_users": len(all_users),
        "map_at_12": round(float(m12), 6),
        "recall_at_12": round(float(r12), 6),
        "candidate_pool_k": int(cand_k),
        "candidate_recall_at_pool": round(float(cr_pool), 6),
        f"candidate_recall_at_{int(cand_k)}": round(float(cr_pool), 6),
        "segments": seg_metrics,
    }


def _load_train_weeks(
    cf_dir: Path,
    train_weeks: Sequence[int],
    drop_all_zero_groups: bool,
    limit_users_per_week: int | None = None,
) -> pd.DataFrame:
    """Load train weeks sequentially without `article_id` string column to stay well under 24GB RAM."""
    cols = ["target_week", "customer_idx", "label"] + list(FEATURE_COLUMNS)
    frames: list[pd.DataFrame] = []
    for w in train_weeks:
        pq_path = cf_dir / f"target_week={int(w)}" / "part-000.parquet"
        df_w = pd.read_parquet(pq_path, columns=cols)
        if limit_users_per_week is not None:
            keep_u = df_w["customer_idx"].unique()[: int(limit_users_per_week)]
            df_w = df_w[df_w["customer_idx"].isin(keep_u)].copy()
        if drop_all_zero_groups:
            pos_sums = df_w.groupby("customer_idx", sort=False)["label"].transform("sum")
            df_w = df_w.loc[pos_sums > 0].copy()
        df_w = df_w.sort_values(["target_week", "customer_idx"], kind="mergesort").reset_index(drop=True)
        frames.append(df_w)
    combined = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()
    return combined


def _load_eval_week(
    cf_dir: Path,
    week_num: int,
    limit_users: int | None = None,
) -> pd.DataFrame:
    cols = ["target_week", "customer_idx", "article_id", "label"] + list(FEATURE_COLUMNS)
    pq_path = cf_dir / f"target_week={int(week_num)}" / "part-000.parquet"
    df_w = pd.read_parquet(pq_path, columns=cols)
    if limit_users is not None:
        keep_u = df_w["customer_idx"].unique()[: int(limit_users)]
        df_w = df_w[df_w["customer_idx"].isin(keep_u)].copy()
    return df_w.sort_values(["target_week", "customer_idx", "article_id"], kind="mergesort").reset_index(
        drop=True
    )


def _compute_shap_and_plot(
    ranker: UnifiedLGBMRanker,
    dev_df: pd.DataFrame,
    feature_cols: list[str],
    sample_size: int,
    seed: int,
    shap_fig_path: Path,
    model_label: str = "L3",
) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    rng = np.random.default_rng(seed)
    n_avail = len(dev_df)
    n_take = min(int(sample_size), n_avail)
    chosen_idx = sorted(rng.choice(n_avail, size=n_take, replace=False).tolist())
    x_sample = dev_df.iloc[chosen_idx][feature_cols].reset_index(drop=True)

    t0 = time.perf_counter()
    contrib = ranker.predict_contrib(x_sample, feature_cols=feature_cols)
    shap_vals = contrib[:, :-1]
    shap_sec = round(time.perf_counter() - t0, 3)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    gain_imp = ranker.booster.feature_importance(importance_type="gain")
    split_imp = ranker.booster.feature_importance(importance_type="split")

    table: list[dict[str, Any]] = []
    for idx, fname in enumerate(feature_cols):
        table.append(
            {
                "feature": fname,
                "mean_abs_shap": round(float(mean_abs_shap[idx]), 6),
                "gain_importance": round(float(gain_imp[idx]), 3),
                "split_importance": int(split_imp[idx]),
            }
        )
    table.sort(key=lambda d: (-d["mean_abs_shap"], -d["gain_importance"], d["feature"]))
    for r_i, row in enumerate(table, start=1):
        row["shap_rank"] = r_i

    shap_fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10.5, 7.8))
    shap.summary_plot(shap_vals, x_sample, max_display=20, show=False)
    plt.title(
        f"LightGBM Ranker ({model_label}) — Exact TreeSHAP (Dev Week 103)",
        fontsize=11.5,
        pad=12,
    )
    plt.tight_layout()
    plt.savefig(shap_fig_path, dpi=200, bbox_inches="tight")
    plt.close("all")

    rank_lookup = {row["feature"]: row for row in table}
    return {
        "sample_size": n_take,
        "elapsed_sec": shap_sec,
        "figure_path": str(shap_fig_path).replace("\\", "/"),
        "visual_affinity_rank": rank_lookup.get("visual_affinity_score"),
        "als_score_rank": rank_lookup.get("als_score"),
        "feature_importance_24": table,
    }


def _benchmark_serving_latency(
    model_path: Path,
    in_memory_ranker: UnifiedLGBMRanker,
    dev_df: pd.DataFrame,
    feature_cols: list[str],
    num_requests: int = 200,
    warmup: int = 20,
) -> dict[str, Any]:
    loaded_ranker = UnifiedLGBMRanker(model_path=model_path)
    loaded_ranker.load()

    # Parity check against in-memory booster on 5,000 rows
    parity_df = dev_df.iloc[: min(5000, len(dev_df))]
    s_mem = in_memory_ranker.predict_scores(parity_df, feature_cols=feature_cols)
    s_disk = loaded_ranker.predict_scores(parity_df, feature_cols=feature_cols)
    max_abs_diff = float(np.max(np.abs(s_mem - s_disk)))

    # Extract 100-candidate request slices
    uids = dev_df["customer_idx"].to_numpy(dtype=np.int32)
    split_idx = np.flatnonzero(np.diff(uids)) + 1
    starts = np.concatenate(([0], split_idx))
    ends = np.concatenate((split_idx, [len(uids)]))
    n_req = min(int(num_requests), len(starts))
    req_frames = [dev_df.iloc[starts[i] : ends[i]][feature_cols] for i in range(n_req)]

    for i in range(min(warmup, len(req_frames))):
        loaded_ranker.predict_scores(req_frames[i], feature_cols=feature_cols)

    lat_ms: list[float] = []
    for frame in req_frames:
        t0 = time.perf_counter()
        loaded_ranker.predict_scores(frame, feature_cols=feature_cols)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(lat_ms, dtype=np.float64)
    return {
        "num_requests": n_req,
        "candidates_per_request": int(np.mean([len(f) for f in req_frames])),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "parity_max_abs_diff": round(max_abs_diff, 10),
        "parity_passed": max_abs_diff < 1e-6,
        "model_file_size_mb": round(model_path.stat().st_size / (1024.0 * 1024.0), 3),
        "num_trees": int(loaded_ranker.booster.num_trees()),
    }


def run_train_lgbm_pipeline(
    smoke_test: bool = False,
    output_override: str | None = None,
    model_override: str | None = None,
    shap_override: str | None = None,
) -> dict[str, Any]:
    """Run full or smoke-test TASK-REC-04 pipeline and generate report + model + SHAP plot."""
    t_start = time.perf_counter()
    paths = get_paths_config()
    model_cfg = get_model_config()
    seed = int(model_cfg.get("seed", 42))
    seed_everything(seed)

    io_paths = resolve_lgbm_paths(
        paths,
        smoke_test=smoke_test,
        output_override=output_override,
        model_override=model_override,
        shap_override=shap_override,
    )

    if smoke_test:
        train_weeks = [102]
        dev_week = 103
        test_week = 103
        limit_users = 1000
        shap_sample_size = 2000
    else:
        train_weeks = [100, 101, 102]
        dev_week = 103
        test_week = 104
        limit_users = None
        shap_sample_size = 50000

    cf_dir = io_paths["candidate_features_dir"]
    tx_dir = io_paths["silver_transactions"]

    print(f"[TASK-REC-04] Loading Dev Week {dev_week} candidates & full Silver ground truth...")
    dev_df = _load_eval_week(cf_dir, dev_week, limit_users=limit_users)
    dev_allowed = set(dev_df["customer_idx"].unique().tolist()) if smoke_test else None
    gt_dev = _load_full_ground_truth(tx_dir, dev_week, allowed_users=dev_allowed)
    if not smoke_test and len(gt_dev) != 72019:
        raise RuntimeError(f"Expected 72019 Dev 103 active users in silver/transactions, got {len(gt_dev)}.")

    print(f"[TASK-REC-04] Loading LambdaRank train weeks {train_weeks} (drop_all_zero_groups=True)...")
    train_rank_df = _load_train_weeks(
        cf_dir, train_weeks, drop_all_zero_groups=True, limit_users_per_week=limit_users
    )

    # 3 Candidate L3 Configurations evaluated strictly on Dev Week 103
    candidates_spec: list[tuple[str, dict[str, Any], bool]] = [
        (
            "L3_lambdarank_default",
            {},
            False,
        ),
        (
            "L3_lambdarank_tuned",
            {
                "num_leaves": 127,
                "learning_rate": 0.03,
                "n_estimators": 1000,
                "early_stopping_rounds": 50,
                "colsample_bytree": 0.75,
                "subsample": 0.8,
                "subsample_freq": 1,
                "min_child_samples": 100,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
                "lambdarank_truncation_level": 12,
            },
            False,
        ),
        (
            "L3_binary_logloss",
            {
                "objective": "binary",
                "metric": "auc",
                "num_leaves": 63,
                "learning_rate": 0.05,
                "n_estimators": 800,
                "early_stopping_rounds": 50,
                "colsample_bytree": 0.8,
                "subsample": 0.8,
                "subsample_freq": 1,
                "min_child_samples": 100,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
            },
            True,
        ),
    ]

    dev_results: dict[str, Any] = {}
    trained_models: dict[str, tuple[UnifiedLGBMRanker, dict[str, Any]]] = {}

    for name, override, use_full_binary in candidates_spec:
        print(f"[TASK-REC-04] Training '{name}'...")
        t_m0 = time.perf_counter()
        if use_full_binary:
            train_bin_df = _load_train_weeks(
                cf_dir, train_weeks, drop_all_zero_groups=False, limit_users_per_week=limit_users
            )
            ranker = UnifiedLGBMRanker()
            ranker.train(
                train_bin_df,
                dev_df,
                feature_cols=FEATURE_COLUMNS,
                drop_all_zero_train_groups=False,
                params_override=override,
                already_sorted=True,
                val_drop_all_zero_for_early_stopping=False,
            )
            n_train_rows = len(train_bin_df)
            del train_bin_df
            gc.collect()
        else:
            ranker = UnifiedLGBMRanker()
            ranker.train(
                train_rank_df,
                dev_df,
                feature_cols=FEATURE_COLUMNS,
                drop_all_zero_train_groups=False,  # already dropped per week in _load_train_weeks
                params_override=override,
                already_sorted=True,
                val_drop_all_zero_for_early_stopping=True,
            )
            n_train_rows = len(train_rank_df)

        scores_dev = ranker.predict_scores(dev_df, feature_cols=FEATURE_COLUMNS)
        metrics_dev = evaluate_ranked_predictions(dev_df, scores_dev, gt_dev, k=12, cand_k=100)
        elapsed_m = round(time.perf_counter() - t_m0, 3)

        dev_results[name] = {
            "train_rows": n_train_rows,
            "best_iteration": ranker.best_iteration,
            "train_eval_sec": elapsed_m,
            "params_override": override,
            **metrics_dev,
        }
        trained_models[name] = (ranker, override)
        print(
            f"  -> {name}: Dev MAP@12={metrics_dev['map_at_12']:.6f}, "
            f"Recall@12={metrics_dev['recall_at_12']:.6f}, best_iter={ranker.best_iteration} ({elapsed_m}s)"
        )

    # Select winning model strictly on Dev Week 103 MAP@12
    best_name = max(
        dev_results.keys(),
        key=lambda k: (dev_results[k]["map_at_12"], dev_results[k]["recall_at_12"]),
    )
    selected_ranker, selected_override = trained_models[best_name]
    io_paths["model"].parent.mkdir(parents=True, exist_ok=True)
    selected_ranker.booster.save_model(str(io_paths["model"]))
    selected_is_binary = str(selected_override.get("objective", "lambdarank")) == "binary"

    # Free non-winning boosters
    for k in list(trained_models.keys()):
        if k != best_name:
            del trained_models[k]
    gc.collect()

    # RQ1 Visual Ablation (`without_visual` using exact winning hyperparameters)
    print(f"[TASK-REC-04] Running RQ1 Visual Ablation ('{best_name}' without visual_affinity_score)...")
    no_vis_cols = get_visual_ablation_feature_cols(FEATURE_COLUMNS)
    t_nv0 = time.perf_counter()
    if selected_is_binary:
        train_bin_df = _load_train_weeks(
            cf_dir, train_weeks, drop_all_zero_groups=False, limit_users_per_week=limit_users
        )
        no_vis_ranker = UnifiedLGBMRanker()
        no_vis_ranker.train(
            train_bin_df,
            dev_df,
            feature_cols=no_vis_cols,
            drop_all_zero_train_groups=False,
            params_override=selected_override,
            already_sorted=True,
            val_drop_all_zero_for_early_stopping=False,
        )
        del train_bin_df
    else:
        no_vis_ranker = UnifiedLGBMRanker()
        no_vis_ranker.train(
            train_rank_df,
            dev_df,
            feature_cols=no_vis_cols,
            drop_all_zero_train_groups=False,
            params_override=selected_override,
            already_sorted=True,
            val_drop_all_zero_for_early_stopping=True,
        )
    del train_rank_df
    gc.collect()

    dev_no_vis_scores = no_vis_ranker.predict_scores(dev_df, feature_cols=no_vis_cols)
    dev_no_vis_metrics = evaluate_ranked_predictions(dev_df, dev_no_vis_scores, gt_dev, k=12, cand_k=100)
    no_vis_train_eval_sec = round(time.perf_counter() - t_nv0, 3)
    print(
        f"  -> L3_without_visual (Dev {dev_week}): MAP@12={dev_no_vis_metrics['map_at_12']:.6f} "
        f"(delta={dev_results[best_name]['map_at_12'] - dev_no_vis_metrics['map_at_12']:+.6f})"
    )

    # Exact TreeSHAP + Serving Latency Benchmark on Dev 103
    print(f"[TASK-REC-04] Computing exact TreeSHAP ({shap_sample_size} rows) & Serving Latency Benchmark...")
    shap_summary = _compute_shap_and_plot(
        ranker=selected_ranker,
        dev_df=dev_df,
        feature_cols=FEATURE_COLUMNS,
        sample_size=shap_sample_size,
        seed=seed,
        shap_fig_path=io_paths["shap_fig"],
        model_label=best_name,
    )
    latency_bench = _benchmark_serving_latency(
        model_path=io_paths["model"],
        in_memory_ranker=selected_ranker,
        dev_df=dev_df,
        feature_cols=FEATURE_COLUMNS,
        num_requests=200,
        warmup=20,
    )

    del dev_df
    gc.collect()

    # LOCKED SINGLE-SHOT FINAL TEST WEEK 104 EVALUATION
    print(f"[TASK-REC-04] Evaluating locked '{best_name}' & RQ1 ablation ONCE on Final Test Week {test_week}...")
    test_df = _load_eval_week(cf_dir, test_week, limit_users=limit_users)
    test_allowed = set(test_df["customer_idx"].unique().tolist()) if smoke_test else None
    gt_test = _load_full_ground_truth(tx_dir, test_week, allowed_users=test_allowed)
    if not smoke_test and len(gt_test) != 68984:
        raise RuntimeError(f"Expected 68984 Test 104 active users in silver/transactions, got {len(gt_test)}.")

    test_with_vis_scores = selected_ranker.predict_scores(test_df, feature_cols=FEATURE_COLUMNS)
    test_with_vis_metrics = evaluate_ranked_predictions(test_df, test_with_vis_scores, gt_test, k=12, cand_k=100)

    test_no_vis_scores = no_vis_ranker.predict_scores(test_df, feature_cols=no_vis_cols)
    test_no_vis_metrics = evaluate_ranked_predictions(test_df, test_no_vis_scores, gt_test, k=12, cand_k=100)

    del test_df
    gc.collect()

    # Compare against L0, L1, L2 & evaluate GATE-REC-1
    baselines_rep = (
        json.loads(io_paths["baselines_report"].read_text(encoding="utf-8"))
        if io_paths["baselines_report"].exists()
        else {}
    )
    als_rep = (
        json.loads(io_paths["als_report"].read_text(encoding="utf-8"))
        if io_paths["als_report"].exists()
        else {}
    )

    dev_l1_map12 = float(
        baselines_rep.get("weeks", {}).get("103", {}).get("baselines", {}).get("L1_hybrid_heuristic", {}).get("map_at_12", 0.0)
    )
    test_l1_map12 = float(
        baselines_rep.get("weeks", {}).get("104", {}).get("baselines", {}).get("L1_hybrid_heuristic", {}).get("map_at_12", 0.0)
    )
    gate_rec1 = evaluate_gate_rec1(
        dev_lgbm_map12=dev_results[best_name]["map_at_12"],
        dev_l1_map12=dev_l1_map12,
        test_lgbm_map12=test_with_vis_metrics["map_at_12"],
        test_l1_map12=test_l1_map12,
    )

    def _ablation_delta(with_m: dict[str, Any], without_m: dict[str, Any]) -> dict[str, Any]:
        seg_deltas: dict[str, Any] = {}
        for seg_k in ("warm_16w_users", "cold_dormant_16w_users"):
            if seg_k in with_m.get("segments", {}) and seg_k in without_m.get("segments", {}):
                seg_deltas[seg_k] = {
                    "with_visual_map12": with_m["segments"][seg_k]["map_at_12"],
                    "without_visual_map12": without_m["segments"][seg_k]["map_at_12"],
                    "delta_visual_map12": round(
                        with_m["segments"][seg_k]["map_at_12"] - without_m["segments"][seg_k]["map_at_12"],
                        6,
                    ),
                }
        return {
            "with_visual": with_m,
            "without_visual": without_m,
            "delta_visual_map12": round(with_m["map_at_12"] - without_m["map_at_12"], 6),
            "delta_visual_recall12": round(with_m["recall_at_12"] - without_m["recall_at_12"], 6),
            "segment_deltas": seg_deltas,
        }

    report = {
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "train_weeks": train_weeks,
        "dev_week": dev_week,
        "test_week": test_week,
        "selected_model_name": best_name,
        "selected_model_path": str(io_paths["model"]).replace("\\", "/"),
        "dev_model_selection": dev_results,
        "final_test_holdout": {
            best_name: test_with_vis_metrics,
        },
        "rq1_visual_ablation": {
            "base_model": best_name,
            "without_visual_best_iteration": no_vis_ranker.best_iteration,
            "without_visual_train_sec": no_vis_train_eval_sec,
            "dev": _ablation_delta(dev_results[best_name], dev_no_vis_metrics),
            "test": _ablation_delta(test_with_vis_metrics, test_no_vis_metrics),
        },
        "shap_and_feature_importance": shap_summary,
        "serving_latency_benchmark": latency_bench,
        "reference_baselines": {
            "L0_age_pop_dev_103": baselines_rep.get("weeks", {}).get("103", {}).get("baselines", {}).get("L0_age_pop"),
            "L0_age_pop_test_104": baselines_rep.get("weeks", {}).get("104", {}).get("baselines", {}).get("L0_age_pop"),
            "L1_hybrid_dev_103": baselines_rep.get("weeks", {}).get("103", {}).get("baselines", {}).get("L1_hybrid_heuristic"),
            "L1_hybrid_test_104": baselines_rep.get("weeks", {}).get("104", {}).get("baselines", {}).get("L1_hybrid_heuristic"),
            "L2_als_dev_103": als_rep.get("evaluation", {}).get("103", {}).get("L2_als_with_age_pop_fallback"),
            "L2_als_test_104": als_rep.get("evaluation", {}).get("104", {}).get("L2_als_with_age_pop_fallback"),
        },
        "gate_rec1": gate_rec1,
    }

    io_paths["report"].parent.mkdir(parents=True, exist_ok=True)
    io_paths["report"].write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[TASK-REC-04] Evaluation report saved to {io_paths['report']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Unified LightGBM Ranker (L3) & evaluate GATE-REC-1.")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--model-out", type=str, default=None)
    parser.add_argument("--shap-out", type=str, default=None)
    args = parser.parse_args()

    run_train_lgbm_pipeline(
        smoke_test=args.smoke_test,
        output_override=args.output,
        model_override=args.model_out,
        shap_override=args.shap_out,
    )


if __name__ == "__main__":
    main()
