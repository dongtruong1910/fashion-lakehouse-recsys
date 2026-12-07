"""Street-to-shop visual search, garment selection and smart outfit display."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import streamlit as st

from src.frontend.components.bbox_drawer import draw_bounding_boxes
from src.frontend.components.image_helper import load_product_image, render_image_compat
from src.frontend.components.product_card import render_product_card


SAMPLE_DIR = Path(__file__).resolve().parents[3] / "data" / "splits" / "fashionpedia_yolo_val" / "images"
DETECTOR_CLASSES = ["top", "outerwear", "pants", "shorts", "skirt", "dress", "shoe", "bag", "hat", "eyewear", "scarf_tie", "belt"]
STATE_PREFIX = "wp6_visual_"


def _search(client, request: dict) -> None:
    try:
        with st.spinner("Đang tìm kiếm sản phẩm…"):
            st.session_state[f"{STATE_PREFIX}response"] = client.visual_search(**request)
            st.session_state[f"{STATE_PREFIX}request"] = request
            st.session_state.pop(f"{STATE_PREFIX}error", None)
    except Exception as exc:
        st.session_state[f"{STATE_PREFIX}error"] = str(exc)


def _show_attributes(attributes: Mapping | None) -> None:
    if not attributes:
        return
    labels = [
        ("product_type", "Kiểu dáng"),
        ("colour", "Màu sắc"),
        ("pattern", "Họa tiết"),
        ("index_group", "Phân khúc"),
    ]
    cols = st.columns(4)
    for col, (name, title) in zip(cols, labels):
        value = attributes.get(name) or {}
        confidence = value.get("confidence")
        suffix = f" · {float(confidence):.0%}" if confidence is not None else ""
        col.metric(title, str(value.get("label") or "—") + suffix)


def _open_visual_detail(client, user: Mapping | None, product: Mapping) -> None:
    if user and user.get("customer_id"):
        try:
            client.record_event(str(user["customer_id"]), str(product["article_id"]), "click")
        except Exception as exc:
            st.warning(f"Chưa ghi nhận được lượt xem: {exc}")
    st.session_state[f"{STATE_PREFIX}detail"] = dict(product)


def _show_outfit(client, user: Mapping | None) -> None:
    source = st.session_state.get(f"{STATE_PREFIX}outfit_source")
    if not source:
        return
    st.subheader("Smart Outfit · Phối cùng sản phẩm")
    try:
        companions = client.get_outfit(str(source["article_id"]), top_k=6)
    except Exception as exc:
        st.error(f"Không tải được gợi ý phối đồ: {exc}")
        return
    if isinstance(companions, dict):
        companions = companions.get("items", companions.get("results", []))
    source_class = source.get("detector_class")
    companions = [p for p in companions or [] if p.get("detector_class") != source_class]
    base_url = getattr(client, "base_url", None) if client.__class__.__name__ == "HttpBackendClient" else None
    with st.container(border=True):
        left, right = st.columns([1, 5])
        with left:
            render_image_compat(load_product_image(source, api_base_url=base_url), full_width=True)
            st.write(source.get("prod_name", source.get("article_id")))
            st.caption(f"Món gốc · {source_class}")
        with right:
            if not companions:
                st.info("Chưa có sản phẩm phối đồ phù hợp.")
            for col, companion in zip(st.columns(min(3, max(1, len(companions)))), companions[:3]):
                with col:
                    render_image_compat(load_product_image(companion, api_base_url=base_url), full_width=True)
                    st.write(companion.get("prod_name", companion.get("article_id")))
                    st.caption(f"{companion.get('detector_class', '')} · {companion.get('explanation', '')}")
                    if st.button("+ Giỏ hàng", key=f"wp6_visual_outfit_cart_{companion.get('article_id')}"):
                        if not user or not user.get("user_id"):
                            st.warning("Đăng nhập để thêm vào giỏ hàng.")
                        else:
                            try:
                                client.add_to_cart(str(user["user_id"]), str(companion["article_id"]))
                                st.session_state["wp6_cart_notice"] = "Đã thêm vào giỏ hàng."
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Không thêm được vào giỏ: {exc}")
            if len(companions) > 3:
                for col, companion in zip(st.columns(3), companions[3:6]):
                    with col:
                        render_image_compat(load_product_image(companion, api_base_url=base_url), full_width=True)
                        st.write(companion.get("prod_name", companion.get("article_id")))
                        st.caption(f"{companion.get('detector_class', '')} · {companion.get('explanation', '')}")
                        if st.button("+ Giỏ hàng", key=f"wp6_visual_outfit_cart_{companion.get('article_id')}"):
                            if not user or not user.get("user_id"):
                                st.warning("Đăng nhập để thêm vào giỏ hàng.")
                            else:
                                try:
                                    client.add_to_cart(str(user["user_id"]), str(companion["article_id"]))
                                    st.session_state["wp6_cart_notice"] = "Đã thêm vào giỏ hàng."
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Không thêm được vào giỏ: {exc}")
    return companions


def render_tab1(client, user: dict | None) -> None:
    """Render Tab 1 with either a real HTTP client or the offline mock client."""
    st.subheader("Street-to-Shop · Visual Search & Smart Outfit")
    left, right = st.columns([1, 1])
    with left:
        upload = st.file_uploader("Tải ảnh trang phục đời thực (JPG/PNG/WEBP)", type=["jpg", "jpeg", "png", "webp"], key="wp6_query_image")
        samples = sorted(p for p in SAMPLE_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})[:24] if SAMPLE_DIR.exists() else []
        selected_sample = st.selectbox("Hoặc chọn ảnh mẫu", ["Không dùng ảnh mẫu"] + [p.name for p in samples], key="wp6_sample_image")
        image_bytes = upload.getvalue() if upload else None
        filename = upload.name if upload else "query.jpg"
        if not image_bytes and selected_sample != "Không dùng ảnh mẫu":
            sample_path = next((p for p in samples if p.name == selected_sample), None)
            if sample_path:
                image_bytes = sample_path.read_bytes()
                filename = sample_path.name
    with right:
        text_query = st.text_input("Mô tả trang phục", placeholder="black oversized hoodie", key="wp6_text_query")
        alpha = st.slider("Tỷ trọng ảnh ↔ chữ (alpha)", 0.0, 1.0, 0.75, 0.05, key="wp6_alpha")
        detector_choice = st.selectbox("Nhóm trang phục", ["Tự động theo YOLO11m"] + DETECTOR_CLASSES, key="wp6_detector_filter")
        colour = st.text_input("Lọc màu (tùy chọn)", key="wp6_colour_filter")
        stage35 = st.checkbox("Bật Stage 3.5 Re-ranker (α=0.7)", value=True, key="wp6_stage35")
        personalization = st.checkbox("Bật cá nhân hóa Two-Tower (β=0.01)", value=bool(user), key="wp6_personalize")
        search_clicked = st.button("Tìm kiếm bằng Thị giác", type="primary", key="wp6_search", use_container_width=True)

    if search_clicked:
        if not image_bytes and not text_query.strip():
            st.warning("Hãy tải ảnh hoặc nhập mô tả để tìm kiếm.")
        else:
            st.session_state.pop("wp6_selected_box", None)
            _search(client, {
                "image_bytes": image_bytes,
                "filename": filename,
                "text_query": text_query.strip() or None,
                "alpha": alpha,
                "detector_class": None if detector_choice.startswith("Tự động") else detector_choice,
                "colour_group_name": colour.strip() or None,
                "customer_id": (user or {}).get("customer_id"),
                "top_k": 12,
                "enable_detection": True,
                "enable_stage35": stage35,
                "enable_personalization": personalization,
            })

    if st.session_state.get(f"{STATE_PREFIX}error"):
        st.error("Tìm kiếm chưa thực hiện được: " + st.session_state[f"{STATE_PREFIX}error"])
    response = st.session_state.get(f"{STATE_PREFIX}response")
    request = st.session_state.get(f"{STATE_PREFIX}request")
    if not response:
        return

    detections = response.get("detections") or []
    selected_box_id = response.get("selected_box_id")
    if len(detections) >= 2 and request and request.get("image_bytes"):
        ids = [int(item.get("box_id", index)) for index, item in enumerate(detections)]
        chosen = st.selectbox(
            "Chọn món đồ cần tìm trên ảnh",
            ids,
            index=ids.index(selected_box_id) if selected_box_id in ids else 0,
            format_func=lambda box_id: next(
                (f"Box #{box_id}: {d.get('detector_class', 'item')} ({float(d.get('confidence', 0)):.0%})" for d in detections if d.get("box_id") == box_id),
                f"Box #{box_id}",
            ),
            key="wp6_selected_box",
        )
        if chosen != selected_box_id:
            _search(client, {**request, "box_id": chosen})
            response = st.session_state.get(f"{STATE_PREFIX}response") or response
            selected_box_id = response.get("selected_box_id")

    if request and request.get("image_bytes"):
        try:
            render_image_compat(
                draw_bounding_boxes(request["image_bytes"], detections, selected_box_id),
                caption="YOLO11m · khung xanh là món được chọn",
                full_width=False,
            )
        except Exception as exc:
            st.info(f"Không hiển thị được ảnh truy vấn: {exc}")
    _show_attributes(response.get("predicted_attributes"))
    latency = response.get("latency_ms")
    if latency is not None:
        st.caption(f"Độ trễ: {float(latency):.1f} ms · YOLO11m → SigLIP → Qdrant → Stage 3.5 → cá nhân hóa")

    results = response.get("results") or []
    st.subheader(f"Kết quả phù hợp · {len(results)} sản phẩm")
    for offset in range(0, min(12, len(results)), 4):
        for col, product in zip(st.columns(4), results[offset:offset + 4]):
            with col:
                render_product_card(
                    product,
                    client=client,
                    user=user,
                    key=f"wp6_visual_{offset}_{product.get('article_id')}",
                    on_detail=lambda p: _open_visual_detail(client, user, p),
                    on_outfit=lambda p: st.session_state.__setitem__(f"{STATE_PREFIX}outfit_source", dict(p)),
                )
    detail = st.session_state.get(f"{STATE_PREFIX}detail")
    if detail:
        with st.expander(f"Chi tiết · {detail.get('prod_name', detail.get('article_id'))}", expanded=True):
            try:
                full = client.get_product_detail(str(detail["article_id"]))
            except Exception:
                full = detail
            st.write(full.get("detail_desc") or full.get("explanation") or "Chưa có mô tả chi tiết.")
            st.caption(f"Loại: {full.get('product_type_name', '—')} · Màu: {full.get('colour_group_name', '—')} · Họa tiết: {full.get('graphical_appearance_name', '—')}")
            if st.button("Đóng chi tiết", key="wp6_visual_close_detail"):
                st.session_state.pop(f"{STATE_PREFIX}detail", None)
                st.rerun()
    _show_outfit(client, user)

