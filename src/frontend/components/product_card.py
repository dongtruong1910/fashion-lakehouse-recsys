"""Shared product presentation and actions for search and storefront."""

from __future__ import annotations

from typing import Callable, Mapping

import streamlit as st

from src.frontend.components.image_helper import load_product_image, render_image_compat


def _score(value: object) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "—"


def render_product_card(
    product: Mapping,
    *,
    client,
    user: Mapping | None,
    key: str,
    on_detail: Callable[[Mapping], None] | None = None,
    on_outfit: Callable[[Mapping], None] | None = None,
) -> None:
    """Render image, metadata, scores and the three shared shopping actions."""
    article_id = str(product.get("article_id", ""))
    with st.container(border=True):
        base_url = getattr(client, "base_url", None) if client.__class__.__name__ == "HttpBackendClient" else None
        render_image_compat(load_product_image(product, api_base_url=base_url), full_width=True)
        st.markdown(f"**{product.get('prod_name') or article_id}**")
        st.caption(f"{product.get('product_type_name', '')} · {product.get('colour_group_name', '')}")
        price = product.get("price", product.get("item_price", 0))
        try:
            st.write(f"Giá: {float(price):.4f}")
        except (TypeError, ValueError):
            st.write("Giá: —")
        sources = product.get("candidate_sources") or []
        if sources:
            st.caption("Nguồn: " + ", ".join(map(str, sources)))
        scores = [
            ("Visual", product.get("visual_similarity")),
            ("Metric", product.get("metric_similarity")),
            ("Final", product.get("final_score")),
        ]
        visible = [f"{label} {_score(value)}" for label, value in scores if value is not None]
        if visible:
            st.caption(" · ".join(visible))
        if product.get("explanation"):
            st.caption(str(product["explanation"]))

        if st.button("Xem chi tiết", key=f"{key}_detail", use_container_width=True):
            if on_detail:
                on_detail(product)
        if st.button("+ Giỏ hàng", key=f"{key}_cart", use_container_width=True):
            if not user or not user.get("user_id"):
                st.warning("Đăng nhập ở thanh bên để thêm sản phẩm vào giỏ.")
            else:
                try:
                    client.add_to_cart(str(user["user_id"]), article_id)
                    st.session_state["wp6_cart_notice"] = "Đã thêm vào giỏ hàng."
                    st.rerun()
                except Exception as exc:
                    st.error(f"Không thể thêm vào giỏ: {exc}")
        if st.button("Phối đồ (Outfit)", key=f"{key}_outfit", use_container_width=True):
            if on_outfit:
                on_outfit(product)

