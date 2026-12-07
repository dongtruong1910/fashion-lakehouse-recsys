"""Live streaming status and reproducible experiment reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.frontend.components.image_helper import render_image_compat


REPO_ROOT = Path(__file__).resolve().parents[3]
TABLES = REPO_ROOT / "reports" / "tables"
FIGURES = REPO_ROOT / "reports" / "figures"


def _report(name: str) -> dict[str, Any] | None:
    path = TABLES / name
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _metric_value(value: Any, suffix: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:,.2f}{suffix}" if isinstance(value, float) else f"{value:,}{suffix}"
    return str(value)


def _render_streaming(client: Any) -> None:
    st.subheader("Streaming · 15 phút gần nhất")
    cache_key = f"wp6_stream_metrics_{type(client).__name__}_{getattr(client, 'base_url', '')}"
    if st.button("Làm mới KPI", key="wp6_stream_refresh"):
        st.session_state.pop(cache_key, None)
    if cache_key not in st.session_state:
        try:
            st.session_state[cache_key] = client.get_streaming_metrics()
        except Exception as exc:
            st.session_state[cache_key] = {"status": "unavailable", "message": str(exc)}
    metrics = st.session_state[cache_key] or {}
    status = metrics.get("status")
    if status != "live":
        st.info(
            "Chưa có luồng streaming trực tiếp. Khởi chạy "
            "spark_jobs/streaming/s1_stream_processor.py và "
            "src/streaming/event_simulator.py để tạo KPI thật. "
            "Khi dùng Mock Mode, các chỉ số này không được giả lập."
        )
        if metrics.get("message"):
            st.caption(str(metrics["message"]))
        return

    kpi = metrics.get("kpi") or {}
    columns = st.columns(4)
    columns[0].metric("Throughput (events/s)", _metric_value(kpi.get("events_per_sec")))
    online = kpi.get("online_share")
    columns[1].metric("Online Share (%)", _metric_value(online * 100 if isinstance(online, (int, float)) else None, "%"))
    p50 = _metric_value(kpi.get("p50_latency_ms"))
    p95 = _metric_value(kpi.get("p95_latency_ms"))
    columns[2].metric("Latency p50 / p95 (ms)", f"{p50} / {p95}")
    columns[3].metric("Tổng sự kiện đã xử lý", _metric_value(kpi.get("total_events_processed")))
    st.caption(f"Trend version: {metrics.get('trend_version') or '—'} · Cập nhật: {kpi.get('last_updated') or '—'}")

    trending = metrics.get("trending_15m") or []
    if trending:
        rows = [
            {
                "article_id": item.get("article_id"),
                "Sản phẩm": item.get("prod_name"),
                "Nhóm": item.get("detector_class"),
                "Màu": item.get("colour_group_name"),
                "trend_score": item.get("trend_score"),
            }
            for item in trending[:15]
        ]
        st.markdown("#### Top 15 trending")
        st.dataframe(rows, use_container_width=True, hide_index=True)
        try:
            import pandas as pd

            frame = pd.DataFrame(rows).set_index("Sản phẩm")["trend_score"]
            st.bar_chart(frame, horizontal=True)
        except (ImportError, TypeError, ValueError):
            pass
    else:
        st.caption("Chưa có sản phẩm trending trong cửa sổ 15 phút.")


def _render_experiments() -> None:
    st.subheader("Số liệu thực nghiệm đã lưu")
    storage = _report("storage_benchmark.json")
    eda = _report("eda_summary.json")
    if storage or eda:
        cols = st.columns(3)
        compression = ((storage or {}).get("summary") or {}).get("compression_ratios", {}).get("raw_csv_to_delta_silver")
        gini = ((eda or {}).get("long_tail_analysis") or {}).get("gini_sold_articles")
        online = ((eda or {}).get("dataset_overview") or {}).get("sales_channel_distribution", {}).get("online_2", {}).get("pct")
        cols[0].metric("Nén CSV → Delta Silver", _metric_value(compression, "×"))
        cols[1].metric("Gini (sản phẩm đã bán)", _metric_value(gini))
        cols[2].metric("Giao dịch online", _metric_value(online, "%"))
        st.caption("Nguồn: reports/tables/storage_benchmark.json, eda_summary.json")

    recsys = _report("recsys_final_comparison.json")
    progression = (recsys or {}).get("progression_l0_to_l4") or []
    if progression:
        st.markdown("#### RecSys L0–L4 · Dev tuần 103 / Test tuần 104")
        st.dataframe(
            [
                {
                    "Giai đoạn": row.get("short_label") or row.get("stage"),
                    "Dev MAP@12": row.get("dev_map_at_12"),
                    "Test MAP@12": row.get("test_map_at_12"),
                    "Dev CandRecall": row.get("dev_cand_recall"),
                    "Test CandRecall": row.get("test_cand_recall"),
                }
                for row in progression
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Ô trống nghĩa là báo cáo nguồn chưa có phép đo đó; không suy diễn giá trị.")

    cv = _report("cv_3tier_evaluation.json")
    tier_b = (cv or {}).get("tier_b_fashionpedia_cross_domain") or {}
    cv_rows = []
    for model_key, label in (("yolo_world_zeroshot", "YOLO-World"), ("yolo11m_onnx_fp16", "YOLO11m ONNX FP16")):
        model = tier_b.get(model_key) or {}
        if model:
            filtered = model.get("filtered_stage35") or {}
            cv_rows.append({
                "Mô hình": label,
                "GT boxes": model.get("num_gt_boxes"),
                "Box Recall @IoU .50": model.get("gt_box_recall_at_iou50"),
                "End-to-End Consistency@10": filtered.get("end_to_end_cat_consistency_at_10"),
            })
    if cv_rows:
        st.markdown("#### Computer Vision · Fashionpedia")
        st.dataframe(cv_rows, use_container_width=True, hide_index=True)

    for name, title in (("spark_optimization_experiments.json", "Spark Optimization"), ("serving_latency.json", "Serving Latency")):
        optional = _report(name)
        if optional:
            with st.expander(f"{title} · {name}"):
                st.json(optional, expanded=False)

    if not any((storage, eda, progression, cv_rows)):
        st.info("Chưa tìm thấy báo cáo thực nghiệm trong reports/tables/.")

    if FIGURES.is_dir():
        images = [p for p in FIGURES.glob("*.png") if p.is_file()]
        if images:
            st.markdown("#### Thư viện biểu đồ")
            groups = {
                "Computer Vision": [p for p in images if p.name.startswith("cv_")],
                "RecSys L0–L4": [p for p in images if p.name.startswith(("recsys_", "lgbm_", "two_tower_"))],
                "Big Data Lakehouse": [p for p in images if not p.name.startswith(("cv_", "recsys_", "lgbm_", "two_tower_"))],
            }
            for tab, (label, paths) in zip(st.tabs(list(groups)), groups.items()):
                with tab:
                    if not paths:
                        st.caption("Chưa có hình trong nhóm này.")
                    else:
                        chosen = st.selectbox("Chọn biểu đồ", paths, format_func=lambda p: p.stem.replace("_", " "), key=f"wp6_figure_{label}")
                        render_image_compat(str(chosen), caption=f"Nguồn: reports/figures/{chosen.name}", full_width=True)


def render_tab3(client: Any) -> None:
    """Render real streaming status and report-backed evaluation only."""
    _render_streaming(client)
    st.divider()
    _render_experiments()
