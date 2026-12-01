"""Streamlit entry point for the four-tab fashion lakehouse demo.

Run offline with ``DEMO_MOCK_MODE=1 streamlit run src/frontend/app.py``.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import streamlit as st

# Streamlit's executable adds the script directory, not necessarily the repo root.
# Resolve from this file so launching the app does not depend on PYTHONPATH.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.frontend.api_client import HttpBackendClient, MockBackendClient
from src.frontend.tabs.tab1_visual_search import render_tab1
from src.frontend.tabs.tab2_storefront_feed import render_tab2
from src.frontend.tabs.tab3_lakehouse_monitor import render_tab3
from src.frontend.tabs.tab4_vn_labeling import render_tab4


PERSONAS = (
    ("Khách mới (Cold-Start Demo)", "demo_cold_user_01", 26),
    ("Demo Ladieswear", "demo_ladieswear_01", 26),
    ("Demo Menswear / Sport", "demo_menswear_sport_01", 26),
)


def _call(action, *, success: str | None = None) -> Any | None:
    """Display an actionable error without exposing a raw exception in the demo."""
    try:
        result = action()
    except Exception as exc:
        st.error(f"Không thực hiện được: {exc}")
        return None
    if success:
        st.success(success)
    return result


def _status(client: Any) -> None:
    with st.sidebar.expander("Trạng thái hệ thống", expanded=False):
        try:
            health = client.get_health()
            ready = client.get_ready()
        except Exception as exc:
            st.warning(f"Không kết nối được API: {exc}")
            return
        st.caption(f"FastAPI: {health.get('status', 'unknown')}")
        deps = ready.get("dependencies", ready)
        for key in ("postgres", "qdrant", "redis", "kafka"):
            value = deps.get(key, "không rõ") if isinstance(deps, dict) else "không rõ"
            if isinstance(value, dict):
                value = value.get("status", "không rõ")
            st.caption(f"{key.title()}: {value}")


def _account(client: Any) -> dict[str, Any] | None:
    st.sidebar.subheader("Tài khoản")
    user = st.session_state.get("user")
    if user:
        st.sidebar.write(f"**{user.get('username', 'Khách')}**")
        st.sidebar.caption(f"ID: {user.get('customer_id', '')[:22]} · Tuổi: {user.get('age_bucket', '—')}")
        if st.sidebar.button("Đăng xuất", use_container_width=True):
            st.session_state.pop("user", None)
            st.rerun()
        return user

    login_tab, register_tab = st.sidebar.tabs(["Đăng nhập", "Đăng ký"])
    with login_tab, st.form("login_form"):
        username = st.text_input("Tên đăng nhập", key="login_username")
        password = st.text_input("Mật khẩu", type="password", key="login_password")
        if st.form_submit_button("Đăng nhập", use_container_width=True):
            result = _call(lambda: client.login(username.strip(), password))
            if result:
                st.session_state["user"] = result
                st.rerun()
    with register_tab, st.form("register_form"):
        username = st.text_input("Tên đăng nhập mới", key="register_username")
        password = st.text_input("Mật khẩu mới", type="password", key="register_password")
        age = st.number_input("Tuổi", min_value=16, max_value=110, value=26)
        if st.form_submit_button("Tạo tài khoản", use_container_width=True):
            result = _call(lambda: client.register(username.strip(), password, int(age)))
            if result:
                st.session_state["user"] = result
                st.rerun()

    with st.sidebar.expander("Chọn nhanh persona demo"):
        st.caption("Các tài khoản mẫu được tạo trong chế độ đang chọn.")
        for label, username, age in PERSONAS:
            if st.button(label, key=f"persona_{username}", use_container_width=True):
                password = "demo_password_123"
                try:
                    result = client.register(username, password, age)
                except Exception:
                    result = _call(lambda: client.login(username, password))
                if result:
                    if isinstance(client, MockBackendClient) and username != "demo_cold_user_01":
                        recent = client.recommend(result["customer_id"], top_k=1)["recent_session_items"]
                        if not recent:
                            group = "Ladieswear" if "ladieswear" in username else "Menswear"
                            examples = [item for item in client.catalog if group in str(item.get("index_group_name", ""))]
                            for item in examples[:2]:
                                client.record_event(result["customer_id"], item["article_id"], "click")
                    st.session_state["user"] = result
                    st.rerun()
    return None


def _cart_and_orders(client: Any, user: dict[str, Any] | None) -> None:
    st.sidebar.divider()
    st.sidebar.subheader("Giỏ hàng")
    if not user or not user.get("user_id"):
        st.sidebar.caption("Đăng nhập để thêm sản phẩm và đặt hàng.")
        return
    user_id = user["user_id"]
    try:
        cart = client.get_cart(user_id)
    except Exception as exc:
        st.sidebar.warning(f"Chưa đọc được giỏ hàng: {exc}")
        return
    items = cart.get("items", [])
    st.sidebar.caption(f"{cart.get('total_items', 0)} sản phẩm")
    for item in items:
        cols = st.sidebar.columns([4, 1])
        cols[0].caption(f"{item.get('prod_name', item.get('article_id'))} × {item.get('quantity', 1)}")
        if cols[1].button("❌", key=f"remove_{item.get('article_id')}", help="Xóa khỏi giỏ"):
            if _call(lambda aid=item["article_id"]: client.remove_from_cart(user_id, aid)) is not None:
                st.rerun()
    st.sidebar.write(f"**Tổng: {float(cart.get('total_amount', 0)):,.4f}**")
    if st.sidebar.button("Đặt mua ngay (ACID Order)", disabled=not items, use_container_width=True):
        order = _call(lambda: client.create_order(user_id))
        if order:
            st.session_state["last_order_id"] = order.get("order_id", "")
            st.rerun()
    if st.session_state.get("last_order_id"):
        st.sidebar.success(f"Đặt hàng thành công: {st.session_state['last_order_id']}")
    with st.sidebar.expander("Đơn hàng đã đặt"):
        orders = _call(lambda: client.list_orders(user_id))
        if not orders:
            return
        for order in orders.get("orders", []):
            st.write(f"**{order.get('order_id', '')}** · {order.get('status', '')}")
            st.caption(f"{order.get('created_at', '')} · {float(order.get('total_amount', 0)):,.4f}")
            for item in order.get("items", []):
                st.caption(f"{item.get('prod_name', item.get('article_id'))} × {item.get('quantity', 1)}")


def main() -> None:
    st.set_page_config(page_title="Fashion Lakehouse Demo", layout="wide")
    st.title("Fashion Lakehouse")
    st.caption("Street-to-Shop · Gợi ý theo phiên · Lakehouse · Chấm điểm mù")

    modes = ["Live FastAPI", "Mock Mode (Offline)"]
    default_mode = 1 if os.getenv("DEMO_MOCK_MODE") == "1" else 0
    mode = st.sidebar.radio("Chế độ kết nối", modes, index=default_mode, key="connection_mode")
    if st.session_state.get("previous_mode") != mode:
        st.session_state["previous_mode"] = mode
        st.session_state.pop("user", None)
    if mode == modes[1]:
        client = MockBackendClient(state=st.session_state.setdefault("mock_backend_state", {}))
    else:
        base_url = st.sidebar.text_input("API_BASE_URL", value=os.getenv("API_BASE_URL", "http://localhost:8000"))
        client = HttpBackendClient(base_url=base_url)
    _status(client)
    user = _account(client)
    _cart_and_orders(client, user)
    if st.session_state.get("wp6_cart_notice"):
        st.sidebar.success(st.session_state.pop("wp6_cart_notice"))

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Visual Search & Outfit", "Storefront & Feed", "Lakehouse & Streaming", "VN Streetwear Labeling"]
    )
    with tab1:
        render_tab1(client, user)
    with tab2:
        render_tab2(client, user)
    with tab3:
        render_tab3(client)
    with tab4:
        render_tab4(client)


if __name__ == "__main__":
    main()
