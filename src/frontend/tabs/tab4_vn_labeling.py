"""Blind relevance labeling and shared-pool scoring for VN Streetwear."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Any, Mapping

from PIL import Image, ImageDraw

from src.frontend.components.image_helper import load_product_image, render_image_compat


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_POOL = REPO_ROOT / "data/raw/vn_streetwear/pooled_eval/blind_pool.json"
SMOKE_DIR = REPO_ROOT / "data/lakehouse_smoke/vn_ui_demo"
SYSTEMS = (
    "whole_image_siglip_baseline",
    "yolo11m_crop_siglip_raw",
    "full_yolo11m_siglip_stage35_filtered",
)
CSV_FIELDS = (
    "query_id",
    "image_name",
    "detector_class",
    "article_id",
    "image_rel_path",
    "prod_name",
    "product_type_name",
    "colour_group_name",
    "relevance_0_to_3",
)


def _read_pool(pool_path: str | Path) -> dict[str, Any]:
    path = Path(pool_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("queries"), list):
        raise ValueError("blind_pool.json phải chứa danh sách queries.")
    return payload


def save_ratings_csv(
    pool: Mapping[str, Any] | str | Path,
    ratings: Mapping[tuple[str, str], int | None],
    output_path: str | Path,
) -> Path:
    """Export the exact nine-column CSV expected by score_vn_blind_ratings.

    Missing scores remain blank so progress can be saved before completion.
    """
    payload = _read_pool(pool) if isinstance(pool, (str, Path)) else pool
    rows: list[dict[str, Any]] = []
    for query in payload["queries"]:
        query_id = str(query["query_id"])
        for candidate in query["blind_candidates"]:
            article_id = str(candidate["article_id"])
            value = ratings.get((query_id, article_id))
            if value is not None and value not in (0, 1, 2, 3):
                raise ValueError("Điểm liên quan chỉ được là 0, 1, 2 hoặc 3.")
            rows.append({
                "query_id": query_id,
                "image_name": query.get("image_name", ""),
                "detector_class": query.get("detector_class", ""),
                "article_id": article_id,
                "image_rel_path": candidate.get("image_rel_path", ""),
                "prod_name": candidate.get("prod_name", ""),
                "product_type_name": candidate.get("product_type_name", ""),
                "colour_group_name": candidate.get("colour_group_name", ""),
                "relevance_0_to_3": "" if value is None else value,
            })
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _draw_smoke_image(path: Path, title: str, colour: str) -> None:
    image = Image.new("RGB", (420, 420), colour)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((60, 65, 360, 340), radius=34, outline="#f8fafc", width=6)
    draw.text((82, 356), title[:35], fill="#f8fafc")
    image.save(path)


def create_smoke_pool(output_dir: str | Path = SMOKE_DIR) -> Path:
    """Create an isolated synthetic 2-query x 5-candidate pool for UI testing."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    products = [
        ("0000000001", "Áo khoác xanh", "Jacket", "Blue", "outerwear", "#1e3a5f"),
        ("0000000002", "Quần đen", "Trousers", "Black", "pants", "#202533"),
        ("0000000003", "Áo thun trắng", "T-shirt", "White", "top", "#6b7895"),
        ("0000000004", "Túi da nâu", "Bag", "Brown", "bag", "#8b5e42"),
        ("0000000005", "Giày trắng", "Shoes", "White", "shoe", "#556b76"),
    ]
    candidates = []
    for article_id, name, product_type, colour, detector_class, hex_colour in products:
        image_path = root / f"{article_id}.png"
        _draw_smoke_image(image_path, name, hex_colour)
        candidates.append({
            "article_id": article_id,
            "image_rel_path": image_path.as_posix(),
            "prod_name": name,
            "product_type_name": product_type,
            "colour_group_name": colour,
            "detector_class": detector_class,
        })
    queries = []
    for index, (label, detector_class, colour) in enumerate((
        ("Áo khoác đường phố", "outerwear", "#304f73"),
        ("Quần streetwear", "pants", "#38414d"),
    ), start=1):
        image_path = root / f"query_{index}.png"
        _draw_smoke_image(image_path, label, colour)
        aids = [item["article_id"] for item in candidates]
        queries.append({
            "query_id": f"smoke_vn_{index:03d}",
            "image_name": image_path.name,
            "image_path": image_path.as_posix(),
            "detector_class": detector_class,
            "blind_candidates": candidates,
            "system_rankings": {
                SYSTEMS[0]: aids,
                SYSTEMS[1]: aids[1:] + aids[:1],
                SYSTEMS[2]: list(reversed(aids)),
            },
        })
    payload = {
        "seed": 42,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "synthetic_ui_smoke_only",
        "systems": list(SYSTEMS),
        "top_k": 5,
        "num_queries": 2,
        "total_pool_pairs": 10,
        "queries": queries,
    }
    pool_path = root / "blind_pool.json"
    pool_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for rater in ("rater_a", "rater_b"):
        save_ratings_csv(payload, {}, root / f"{rater}.csv")
    return pool_path


def score_saved_ratings(
    pool_path: str | Path,
    rater_a_csv: str | Path,
    rater_b_csv: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Delegate nDCG@10 and Cohen's Kappa to the repository's evaluator."""
    from src.cv.vn_pooled_eval import score_vn_blind_ratings

    return score_vn_blind_ratings(
        pool_path=pool_path,
        rater_a_csv=rater_a_csv,
        rater_b_csv=rater_b_csv,
        output_path=output_path,
        update_3tier_report=False,
    )


def _ratings_from_csv(path: Path) -> dict[tuple[str, str], int]:
    if not path.is_file():
        return {}
    ratings = {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            raw = str(row.get("relevance_0_to_3", "")).strip()
            if raw in {"0", "1", "2", "3"}:
                ratings[(str(row["query_id"]), str(row["article_id"]))] = int(raw)
    return ratings


def _query_image(query: Mapping[str, Any]) -> Image.Image:
    path = Path(str(query.get("image_path") or ""))
    if path.is_file():
        try:
            with Image.open(path) as original:
                return original.convert("RGB")
        except (OSError, ValueError):
            pass
    return load_product_image({"article_id": query.get("query_id"), "prod_name": "Ảnh query chưa có", "detector_class": query.get("detector_class")})


def _candidate_image(candidate: Mapping[str, Any], pool_path: Path) -> Image.Image:
    """Allow images created next to a smoke pool; use catalog fallback otherwise."""
    raw = str(candidate.get("image_rel_path") or "")
    image_path = Path(raw)
    try:
        if image_path.is_absolute() and image_path.resolve().is_relative_to(pool_path.parent.resolve()) and image_path.is_file():
            with Image.open(image_path) as original:
                return original.convert("RGB")
    except (OSError, ValueError):
        pass
    return load_product_image(candidate)


def render_tab4(client: Any = None) -> None:
    """Render offline-safe blind labeling, CSV export and shared-pool scoring."""
    import streamlit as st

    st.subheader("VN Streetwear · chấm mù độ liên quan")
    st.caption("Điểm 0: sai nhóm · 1: đúng nhóm, sai màu/kiểu · 2: đúng nhóm và màu · 3: gần như giống hệt.")
    rater = st.radio("Người chấm", ("rater_a", "rater_b"), horizontal=True, key="wp6_rater")
    if "wp6_pool_path" not in st.session_state:
        st.session_state["wp6_pool_path"] = str(DEFAULT_POOL)
    if st.button("Tạo Pool Thử Nghiệm (Smoke Demo)", key="wp6_create_smoke"):
        try:
            path = create_smoke_pool()
            st.session_state["wp6_pool_path"] = str(path)
            st.success(f"Đã tạo tập thử nghiệm synthetic: {path}")
            st.rerun()
        except (OSError, ValueError) as exc:
            st.error(f"Không tạo được Smoke Pool: {exc}")
    st.text_input("Đường dẫn blind_pool.json", key="wp6_pool_path")
    pool_path = Path(st.session_state["wp6_pool_path"])
    try:
        pool = _read_pool(pool_path)
        queries = pool["queries"]
        if not queries:
            st.info("Pool hiện chưa có query nào.")
            return
    except (OSError, ValueError, KeyError) as exc:
        st.info(f"Chưa đọc được pool ở {pool_path}. Hãy chọn file thật hoặc tạo Smoke Pool. ({exc})")
        return
    if pool.get("mode") == "synthetic_ui_smoke_only":
        st.warning("Đây là dữ liệu giả lập để thử giao diện, không phải kết quả thực nghiệm VN Streetwear.")

    csv_path = pool_path.parent / f"{rater}.csv"
    stored = _ratings_from_csv(csv_path)
    buf_key = f"wp6_ratings_buf_{pool_path}_{rater}"
    ratings_buf: dict[tuple[str, str], int | None] = st.session_state.setdefault(buf_key, {})
    for pair_key, score_val in stored.items():
        ratings_buf.setdefault(pair_key, score_val)

    key_prefix = f"wp6_rating_{pool_path}_{rater}"
    index_key = f"wp6_query_index_{pool_path}"
    index = min(max(int(st.session_state.get(index_key, 0)), 0), len(queries) - 1)
    st.session_state[index_key] = index
    query = queries[index]
    total = sum(len(item.get("blind_candidates", [])) for item in queries)
    rated = sum(
        (ratings_buf.get((str(q["query_id"]), str(candidate["article_id"]))) in (0, 1, 2, 3))
        for q in queries for candidate in q.get("blind_candidates", [])
    )
    st.progress(rated / max(total, 1), text=f"{rater}: {rated}/{total} cặp đã chấm")
    st.caption(f"Ảnh {index + 1}/{len(queries)} · {query.get('query_id')} · nhóm {query.get('detector_class')}")
    left, right = st.columns([1, 2])
    with left:
        render_image_compat(_query_image(query), caption="Ảnh đường phố cần tìm", full_width=True)
    with right:
        st.markdown("#### Ứng viên ẩn danh")
        for candidate in query.get("blind_candidates", []):
            qid = str(query["query_id"])
            aid = str(candidate["article_id"])
            pair_key = (qid, aid)
            label_key = f"{key_prefix}_{qid}_{aid}"
            if label_key not in st.session_state and pair_key in ratings_buf:
                st.session_state[label_key] = ratings_buf[pair_key]

            def _sync_rating(pk: tuple[str, str] = pair_key, lk: str = label_key) -> None:
                ratings_buf[pk] = st.session_state.get(lk)

            with st.container(border=True):
                pic_col, info_col = st.columns([1, 2])
                with pic_col:
                    render_image_compat(_candidate_image(candidate, pool_path), full_width=True)
                with info_col:
                    st.write(candidate.get("prod_name") or aid)
                    st.caption(f"{candidate.get('product_type_name', '—')} · {candidate.get('colour_group_name', '—')}")
                    st.radio(
                        "Độ liên quan (0–3)",
                        (0, 1, 2, 3),
                        index=None,
                        horizontal=True,
                        key=label_key,
                        on_change=_sync_rating,
                    )

    nav_left, nav_right = st.columns(2)
    if nav_left.button("Ảnh trước", disabled=index == 0, key="wp6_prev_query"):
        st.session_state[index_key] = index - 1
        st.rerun()
    if nav_right.button("Ảnh sau", disabled=index >= len(queries) - 1, key="wp6_next_query"):
        st.session_state[index_key] = index + 1
        st.rerun()

    if st.button("Lưu tiến độ CSV", key="wp6_save_ratings"):
        ratings = {
            (str(q["query_id"]), str(candidate["article_id"])): ratings_buf.get(
                (str(q["query_id"]), str(candidate["article_id"]))
            )
            for q in queries for candidate in q.get("blind_candidates", [])
        }
        try:
            saved = save_ratings_csv(pool, ratings, csv_path)
            st.success(f"Đã lưu {saved}. Chấm đủ tất cả cặp trước khi tính điểm.")
        except (OSError, ValueError) as exc:
            st.error(f"Không lưu được CSV: {exc}")

    st.divider()
    st.markdown("#### nDCG@10 và Cohen's Kappa")
    st.caption("Chọn CSV của hai người chấm hoặc dùng rater_a.csv / rater_b.csv đã lưu cạnh blind_pool.json.")
    upload_a = st.file_uploader("CSV rater_a", type="csv", key="wp6_upload_a")
    upload_b = st.file_uploader("CSV rater_b", type="csv", key="wp6_upload_b")
    if st.button("Chấm điểm & Tính Kappa", key="wp6_score"):
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                paths = []
                for name, upload in (("rater_a", upload_a), ("rater_b", upload_b)):
                    if upload is None:
                        paths.append(pool_path.parent / f"{name}.csv")
                    else:
                        temp_path = Path(temp_dir) / f"{name}.csv"
                        temp_path.write_bytes(upload.getvalue())
                        paths.append(temp_path)
                result = score_saved_ratings(pool_path, paths[0], paths[1], pool_path.parent / "vn_ui_score.json")
            agreement = result.get("inter_annotator_agreement") or {}
            st.success(f"Đã chấm {result.get('num_queries')} ảnh, {result.get('total_rated_pairs')} cặp.")
            st.metric("Cohen's Kappa", agreement.get("cohens_kappa_exact") if agreement.get("cohens_kappa_exact") is not None else "N/A")
            st.dataframe(
                [{"Hệ thống": name, "nDCG@10": values.get("ndcg_at_10"), "P@5": values.get("precision_at_5_ge2"), "MRR@10": values.get("mrr_at_10_ge2")} for name, values in result.get("systems", {}).items()],
                hide_index=True,
                use_container_width=True,
            )
            st.caption(f"Kết quả đã lưu: {pool_path.parent / 'vn_ui_score.json'}")
        except (OSError, ValueError, KeyError, ImportError) as exc:
            st.error(f"Chưa thể chấm điểm: {exc}. Hai CSV phải có đủ điểm 0–3 cho mọi cặp trong pool.")
