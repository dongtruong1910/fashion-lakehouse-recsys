"""Personalized feed, storefront catalog and measured product dwell events."""

from __future__ import annotations

import time
from typing import Mapping

import streamlit as st

from src.frontend.components.image_helper import load_product_image, render_image_compat
from src.frontend.components.product_card import render_product_card


DETECTOR_CLASSES = ["top", "outerwear", "pants", "shorts", "skirt", "dress", "shoe", "bag", "hat", "eyewear", "scarf_tie", "belt"]
STATE_PREFIX = "wp6_store_"


def _record_dwell(client, user: Mapping | None) -> int | None:
    active = st.session_state.get("active_detail_article_id")
    started = st.session_state.get("detail_opened_ts")
    if not active or started is None:
        return None
    dwell_ms = max(0, int((time.time() - float(started)) * 1000))
    st.session_state.pop("active_detail_article_id", None)
    st.session_state.pop("detail_opened_ts", None)
    if not (user and user.get("customer_id")):
        return None
    try:
        client.record_event(str(user["customer_id"]), str(active), "view", dwell_time_ms=dwell_ms)
    except Exception as exc:
        st.session_state[f"{STATE_PREFIX}notice"] = f"Không ghi nhận được thời gian xem: {exc}"
        return None
    return dwell_ms


def _open_detail(client, user: Mapping | None, product: Mapping) -> None:
    article_id = str(product["article_id"])
    active = st.session_state.get("active_detail_article_id")
    if active != article_id:
        _record_dwell(client, user)
    if user and user.get("customer_id"):
        try:
            client.record_event(str(user["customer_id"]), article_id, "click")
        except Exception as exc:
            st.session_state[f"{STATE_PREFIX}notice"] = f"Không ghi nhận được lượt nhấp: {exc}"
    st.session_state["active_detail_article_id"] = article_id
    st.session_state["detail_opened_ts"] = time.time()
    st.session_state[f"{STATE_PREFIX}detail_fallback"] = dict(product)
    st.rerun()


def _show_detail(client, user: Mapping | None) -> None:
    article_id = st.session_state.get("active_detail_article_id")
    if not article_id:
        return
    try:
        product = client.get_product_detail(str(article_id))
    except Exception:
        product = st.session_state.get(f"{STATE_PREFIX}detail_fallback") or {}
    if not product:
        return
    st.subheader("Chi tiết sản phẩm")
    with st.container(border=True):
        photo, description = st.columns([1, 2])
        with photo:
            base_url = getattr(client, "base_url", None) if client.__class__.__name__ == "HttpBackendClient" else None
            render_image_compat(load_product_image(product, api_base_url=base_url), full_width=True)
        with description:
            st.markdown(f"### {product.get('prod_name', article_id)}")
            st.write(product.get("detail_desc") or "Chưa có mô tả chi tiết.")
            for label, field in [
                ("Loại", "product_type_name"),
                ("Màu", "colour_group_name"),
                ("Họa tiết", "graphical_appearance_name"),
                ("Phân khúc", "index_group_name"),
                ("Doanh số tuần", "item_sales_1w"),
            ]:
                st.caption(f"{label}: {product.get(field, '—')}")
            actions = st.columns(3)
            if actions[0].button("Thêm vào giỏ hàng", key="wp6_detail_cart"):
                if not user or not user.get("user_id"):
                    st.warning("Đăng nhập ở thanh bên để thêm sản phẩm.")
                else:
                    try:
                        client.add_to_cart(str(user["user_id"]), str(article_id))
                        st.session_state["wp6_cart_notice"] = "Đã thêm vào giỏ hàng."
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Không thêm được vào giỏ: {exc}")
            if actions[1].button("Xem gợi ý phối đồ", key="wp6_detail_outfit"):
                st.session_state[f"{STATE_PREFIX}outfit"] = dict(product)
            if actions[2].button("Đóng chi tiết", key="wp6_detail_close"):
                dwell_ms = _record_dwell(client, user)
                if dwell_ms is not None and not st.session_state.get(f"{STATE_PREFIX}notice"):
                    st.session_state[f"{STATE_PREFIX}success"] = f"Đã ghi nhận thời gian xem {dwell_ms / 1000:.1f} giây → cập nhật Real-time Feed!"
                st.rerun()


def _show_outfit(client, user: Mapping | None) -> None:
    source = st.session_state.get(f"{STATE_PREFIX}outfit")
    if not source:
        return
    st.subheader("Smart Outfit")
    try:
        companions = client.get_outfit(str(source["article_id"]), top_k=6)
    except Exception as exc:
        st.error(f"Không tải được gợi ý phối đồ: {exc}")
        return
    if isinstance(companions, dict):
        companions = companions.get("items", companions.get("results", []))
    companions = [p for p in (companions or []) if p.get("detector_class") != source.get("detector_class")]
    st.caption(f"Phối cùng {source.get('prod_name', source.get('article_id'))} ({source.get('detector_class')})")
    for offset in range(0, min(6, len(companions)), 3):
        for col, product in zip(st.columns(3), companions[offset:offset + 3]):
            with col:
                render_product_card(
                    product,
                    client=client,
                    user=user,
                    key=f"wp6_store_outfit_{offset}_{product.get('article_id')}",
                    on_detail=lambda p: _open_detail(client, user, p),
                    on_outfit=lambda p: st.session_state.__setitem__(f"{STATE_PREFIX}outfit", dict(p)),
                )


def _show_feed(client, user: Mapping | None) -> None:
    st.subheader("Gợi ý cá nhân hóa thời gian thực")
    if not user or not user.get("customer_id"):
        st.info("Chọn persona hoặc đăng nhập ở thanh bên để xem feed cá nhân hóa.")
        return
    customer_id = str(user["customer_id"])
    st.caption(f"Khách hàng: {customer_id}")
    st.button("Làm mới Gợi ý (Refresh)", key="wp6_feed_refresh")
    try:
        feed = client.recommend(customer_id, top_k=12, age_bucket=user.get("age_bucket"))
    except Exception as exc:
        st.error(f"Không tải được gợi ý: {exc}")
        return
    latency = feed.get("latency_ms")
    if latency is not None:
        st.caption(f"Thời gian phản hồi: {float(latency):.1f} ms")
    recent = feed.get("recent_session_items") or []
    st.caption("Tương tác vừa ghi nhận trong phiên (recent_session_items)")
    if recent:
        for offset in range(0, min(15, len(recent)), 5):
            for col, article_id in zip(st.columns(5), recent[offset:offset + 5]):
                with col:
                    with st.container(border=True):
                        st.caption(str(article_id))
    else:
        st.write("Chưa có tương tác nào trong phiên.")
    recommendations = feed.get("recommendations") or []
    for offset in range(0, min(12, len(recommendations)), 4):
        for col, product in zip(st.columns(4), recommendations[offset:offset + 4]):
            with col:
                render_product_card(
                    product,
                    client=client,
                    user=user,
                    key=f"wp6_feed_{offset}_{product.get('article_id')}",
                    on_detail=lambda p: _open_detail(client, user, p),
                    on_outfit=lambda p: st.session_state.__setitem__(f"{STATE_PREFIX}outfit", dict(p)),
                )


def _show_catalog(client, user: Mapping | None) -> None:
    st.subheader("Khám phá cửa hàng")
    try:
        options = client.list_products(page=1, page_size=1).get("filters", {})
    except Exception:
        options = {}
    classes = [str(name) for name in options.get("detector_classes", DETECTOR_CLASSES)]
    colours = [str(name) for name in options.get("colours", [])]
    filters = st.columns(4)
    search = filters[0].text_input("Tìm tên sản phẩm", key="wp6_catalog_search")
    detector = filters[1].selectbox("Nhóm", ["Tất cả"] + classes, key="wp6_catalog_class")
    colour = filters[2].selectbox("Màu", ["Tất cả"] + colours, key="wp6_catalog_colour")
    sort_by = filters[3].selectbox("Sắp xếp", ["popular", "trending", "price_asc", "price_desc"], key="wp6_catalog_sort")
    signature = (search, detector, colour, sort_by)
    if st.session_state.get(f"{STATE_PREFIX}filter_signature") != signature:
        st.session_state[f"{STATE_PREFIX}filter_signature"] = signature
        st.session_state[f"{STATE_PREFIX}page"] = 1
    page = int(st.session_state.setdefault(f"{STATE_PREFIX}page", 1))
    try:
        catalog = client.list_products(
            page=page,
            page_size=24,
            detector_class=None if detector == "Tất cả" else detector,
            colour_group_name=None if colour == "Tất cả" else colour,
            search=search.strip() or None,
            sort_by=sort_by,
        )
    except Exception as exc:
        st.error(f"Không tải được danh mục sản phẩm: {exc}")
        return
    products = catalog.get("items") or []
    total = int(catalog.get("total", len(products)))
    page_size = int(catalog.get("page_size", 24))
    st.caption(f"Trang {page} · {total} sản phẩm")
    navigation = st.columns(2)
    if navigation[0].button("Trang trước", disabled=page <= 1, key="wp6_page_previous"):
        st.session_state[f"{STATE_PREFIX}page"] = page - 1
        st.rerun()
    if navigation[1].button("Trang sau", disabled=page * page_size >= total, key="wp6_page_next"):
        st.session_state[f"{STATE_PREFIX}page"] = page + 1
        st.rerun()
    if not products:
        st.info("Không có sản phẩm khớp bộ lọc.")
    for offset in range(0, len(products), 4):
        for col, product in zip(st.columns(4), products[offset:offset + 4]):
            with col:
                render_product_card(
                    product,
                    client=client,
                    user=user,
                    key=f"wp6_catalog_{page}_{offset}_{product.get('article_id')}",
                    on_detail=lambda p: _open_detail(client, user, p),
                    on_outfit=lambda p: st.session_state.__setitem__(f"{STATE_PREFIX}outfit", dict(p)),
                )


def render_tab2(client, user: dict | None) -> None:
    """Render Tab 2 with real-time recommendations and a browseable catalog."""
    if st.session_state.get(f"{STATE_PREFIX}notice"):
        st.warning(st.session_state.pop(f"{STATE_PREFIX}notice"))
    if st.session_state.get(f"{STATE_PREFIX}success"):
        st.success(st.session_state.pop(f"{STATE_PREFIX}success"))
    _show_feed(client, user)
    st.divider()
    _show_detail(client, user)
    _show_outfit(client, user)
    _show_catalog(client, user)

