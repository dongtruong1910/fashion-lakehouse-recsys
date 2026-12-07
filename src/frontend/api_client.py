"""The Streamlit-facing REST client and an offline, contract-shaped demo client."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from pathlib import Path
import time
from typing import Any, MutableMapping, Protocol
import uuid

try:
    import httpx
except ImportError:  # Offline tests can exercise MockBackendClient without Live dependencies.
    httpx = None  # type: ignore[assignment]

from src.contracts.schemas import FashionEvent
from src.utils.id_utils import article_id_to_rel_image_path, normalize_article_id


class FashionAPIError(RuntimeError):
    """A concise error suitable for display with ``st.error``."""


class BaseFashionClient(Protocol):
    def get_health(self) -> dict[str, Any]: ...
    def get_ready(self) -> dict[str, Any]: ...
    def register(self, username: str, password: str, age: int) -> dict[str, Any]: ...
    def login(self, username: str, password: str) -> dict[str, Any]: ...
    def list_products(self, page: int = 1, page_size: int = 24,
                      detector_class: str | None = None, colour_group_name: str | None = None,
                      search: str | None = None, sort_by: str = "popular") -> dict[str, Any]: ...
    def get_product_detail(self, article_id: str) -> dict[str, Any]: ...
    def get_cart(self, user_id: str) -> dict[str, Any]: ...
    def add_to_cart(self, user_id: str, article_id: str, quantity: int = 1) -> dict[str, Any]: ...
    def remove_from_cart(self, user_id: str, article_id: str) -> dict[str, Any]: ...
    def create_order(self, user_id: str, sales_channel_id: int = 2) -> dict[str, Any]: ...
    def list_orders(self, user_id: str) -> dict[str, Any]: ...
    def visual_search(self, image_bytes: bytes | None = None, filename: str = "query.jpg",
                      text_query: str | None = None, alpha: float = 0.75,
                      detector_class: str | None = None, colour_group_name: str | None = None,
                      customer_id: str | None = None, top_k: int = 12,
                      box_id: int | None = None, enable_detection: bool = True,
                      enable_stage35: bool = True,
                      enable_personalization: bool = True) -> dict[str, Any]: ...
    def recommend(self, customer_id: str, top_k: int = 12,
                  age_bucket: str | None = None) -> dict[str, Any]: ...
    def get_outfit(self, article_id: str, top_k: int = 6) -> list[dict[str, Any]]: ...
    def record_event(self, customer_id: str, article_id: str, event_type: str,
                     price: float = 0.0, sales_channel_id: int = 2,
                     dwell_time_ms: int | None = None) -> dict[str, Any]: ...
    def get_streaming_metrics(self) -> dict[str, Any]: ...


FashionAPIClient = BaseFashionClient


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _event(customer_id: str, article_id: str, event_type: str, price: float,
           sales_channel_id: int, dwell_time_ms: int | None) -> dict[str, Any]:
    now = _utc_now()
    return FashionEvent(
        event_id=str(uuid.uuid4()), event_time=now, ingest_time=now,
        customer_id=customer_id, article_id=article_id, event_type=event_type,
        source="ui", price=price, sales_channel_id=sales_channel_id,
        original_t_dat=None, dwell_time_ms=dwell_time_ms,
    ).model_dump()


class HttpBackendClient:
    """Thin, synchronous client for the member-2 FastAPI contract."""

    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = 30.0) -> None:
        if httpx is None:
            raise FashionAPIError("Live Mode cần thư viện httpx. Chạy: pip install httpx")
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._http.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException as exc:
            raise FashionAPIError("FastAPI phản hồi quá lâu. Kiểm tra dịch vụ rồi thử lại.") from exc
        except httpx.ConnectError as exc:
            raise FashionAPIError(f"Không kết nối được FastAPI tại {self.base_url}.") from exc
        except httpx.HTTPStatusError as exc:
            try:
                detail = exc.response.json().get("detail", exc.response.text)
            except ValueError:
                detail = exc.response.text
            raise FashionAPIError(f"FastAPI trả lỗi {exc.response.status_code}: {detail}") from exc
        except (httpx.RequestError, ValueError) as exc:
            raise FashionAPIError(f"Không đọc được phản hồi FastAPI: {exc}") from exc

    def get_health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def get_ready(self) -> dict[str, Any]:
        return self._request("GET", "/ready")

    def register(self, username: str, password: str, age: int) -> dict[str, Any]:
        return self._request("POST", "/api/v1/auth/register", json={"username": username, "password": password, "age": age})

    def login(self, username: str, password: str) -> dict[str, Any]:
        return self._request("POST", "/api/v1/auth/login", json={"username": username, "password": password})

    def list_products(self, page: int = 1, page_size: int = 24, detector_class: str | None = None,
                      colour_group_name: str | None = None, search: str | None = None,
                      sort_by: str = "popular") -> dict[str, Any]:
        params = {"page": page, "page_size": page_size, "sort_by": sort_by}
        params.update({k: v for k, v in {"detector_class": detector_class,
                       "colour_group_name": colour_group_name, "search": search}.items() if v})
        return self._request("GET", "/api/v1/products", params=params)

    def get_product_detail(self, article_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/products/{normalize_article_id(article_id)}")

    def get_cart(self, user_id: str) -> dict[str, Any]:
        return self._request("GET", "/api/v1/cart", params={"user_id": user_id})

    def add_to_cart(self, user_id: str, article_id: str, quantity: int = 1) -> dict[str, Any]:
        return self._request("POST", "/api/v1/cart/items", json={"user_id": user_id,
                            "article_id": normalize_article_id(article_id), "quantity": quantity})

    def remove_from_cart(self, user_id: str, article_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/api/v1/cart/items/{normalize_article_id(article_id)}",
                             params={"user_id": user_id})

    def create_order(self, user_id: str, sales_channel_id: int = 2) -> dict[str, Any]:
        return self._request("POST", "/api/v1/orders", json={"user_id": user_id,
                            "sales_channel_id": sales_channel_id})

    def list_orders(self, user_id: str) -> dict[str, Any]:
        return self._request("GET", "/api/v1/orders", params={"user_id": user_id})

    def visual_search(self, image_bytes: bytes | None = None, filename: str = "query.jpg",
                      text_query: str | None = None, alpha: float = 0.75,
                      detector_class: str | None = None, colour_group_name: str | None = None,
                      customer_id: str | None = None, top_k: int = 12, box_id: int | None = None,
                      enable_detection: bool = True, enable_stage35: bool = True,
                      enable_personalization: bool = True) -> dict[str, Any]:
        if not image_bytes and not (text_query or "").strip():
            raise FashionAPIError("Hãy tải ảnh hoặc nhập từ khóa tìm kiếm.")
        fields = {"alpha": str(alpha), "top_k": str(top_k), "enable_detection": str(enable_detection).lower(),
                  "enable_stage35": str(enable_stage35).lower(),
                  "enable_personalization": str(enable_personalization).lower()}
        fields.update({k: str(v) for k, v in {"text_query": text_query, "detector_class": detector_class,
                       "colour_group_name": colour_group_name, "customer_id": customer_id,
                       "box_id": box_id}.items() if v is not None and v != ""})
        files = {"image": (filename, image_bytes, "application/octet-stream")} if image_bytes else None
        return self._request("POST", "/api/v1/visual-search", data=fields, files=files)

    def recommend(self, customer_id: str, top_k: int = 12,
                  age_bucket: str | None = None) -> dict[str, Any]:
        params = {"top_k": top_k}
        if age_bucket:
            params["age_bucket"] = age_bucket
        return self._request("GET", f"/api/v1/recommend/{customer_id}", params=params)

    def get_outfit(self, article_id: str, top_k: int = 6) -> list[dict[str, Any]]:
        return self._request("GET", f"/api/v1/outfit/{normalize_article_id(article_id)}",
                             params={"top_k": top_k})

    def record_event(self, customer_id: str, article_id: str, event_type: str,
                     price: float = 0.0, sales_channel_id: int = 2,
                     dwell_time_ms: int | None = None) -> dict[str, Any]:
        payload = _event(customer_id, article_id, event_type, price, sales_channel_id, dwell_time_ms)
        return self._request("POST", "/api/v1/events", json=payload)

    def get_streaming_metrics(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/metrics/streaming")


_CLASSES = ("top", "outerwear", "pants", "shorts", "skirt", "dress", "shoe",
            "bag", "hat", "eyewear", "scarf_tie", "belt")
_TYPES = ("T-shirt", "Jacket", "Trousers", "Shorts", "Skirt", "Dress", "Sneakers",
          "Bag", "Hat/beanie", "Sunglasses", "Scarf", "Belt")
_COLOURS = ("Black", "White", "Blue", "Red", "Green", "Beige")
_COMPLEMENTARY_FALLBACK = {
    "top": ["pants", "shorts", "skirt", "outerwear", "shoe", "bag"],
    "outerwear": ["top", "pants", "dress", "shoe", "bag"],
    "pants": ["top", "outerwear", "shoe", "belt", "bag"],
    "shorts": ["top", "shoe", "hat", "eyewear"],
    "skirt": ["top", "outerwear", "shoe", "bag"],
    "dress": ["outerwear", "shoe", "bag", "hat", "eyewear"],
    "shoe": ["pants", "dress", "top", "skirt", "bag"],
    "bag": ["dress", "top", "outerwear", "pants", "shoe"],
}


def _synthetic_catalog() -> list[dict[str, Any]]:
    products = []
    for class_idx, garment_class in enumerate(_CLASSES):
        for variant in range(12):
            aid = f"{100000000 + class_idx * 100 + variant:010d}"
            products.append({
                "article_id": aid, "prod_name": f"{_COLOURS[variant % len(_COLOURS)]} {_TYPES[class_idx]} {variant + 1}",
                "product_type_name": _TYPES[class_idx], "detector_class": garment_class,
                "colour_group_name": _COLOURS[variant % len(_COLOURS)], "graphical_appearance_name": "Solid",
                "index_group_name": "Ladieswear" if class_idx % 2 == 0 else "Menswear",
                "detail_desc": "Synthetic product for offline UI demonstration",
                "image_rel_path": article_id_to_rel_image_path(aid),
                "price": round(0.015 + class_idx * 0.002 + variant * 0.001, 4),
                "item_sales_1w": 72 - class_idx * 3 - variant,
                "item_sales_4w": 200 - class_idx * 5 - variant,
                "item_trend_ratio": round(1.0 + variant * 0.1, 2),
            })
    return products


@lru_cache(maxsize=4)
def _read_catalog(path: str) -> tuple[dict[str, Any], ...]:
    parquet = Path(path)
    if not parquet.exists():
        return tuple(_synthetic_catalog())
    try:
        import pandas as pd

        data = pd.read_parquet(parquet)
        rows = data.to_dict("records")
        products = []
        for row in rows:
            try:
                aid = normalize_article_id(row["article_id"])
            except ValueError:
                continue
            clean = {key: value.item() if hasattr(value, "item") else value
                     for key, value in row.items()}
            clean["article_id"] = aid
            clean["price"] = float(clean.get("item_price") or clean.get("price") or 0)
            clean["image_rel_path"] = clean.get("image_rel_path") or article_id_to_rel_image_path(aid)
            products.append(clean)
        if products:
            return tuple(products)
    except (ImportError, OSError, ValueError):
        pass
    return tuple(_synthetic_catalog())


REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_repo_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    return REPO_ROOT / p


def _catalog(path: str) -> tuple[dict[str, Any], ...]:
    resolved = str(_resolve_repo_path(path))
    try:
        import streamlit as st
        return st.cache_resource(show_spinner=False)(_read_catalog)(resolved)
    except ImportError:
        return _read_catalog(resolved)


class MockBackendClient:
    """In-memory API-shaped demo. Pass ``st.session_state`` storage for rerun persistence."""

    def __init__(self, catalog_parquet: str = "data/lakehouse/gold/item_features_latest.parquet",
                 state: MutableMapping[str, Any] | None = None) -> None:
        self.catalog = list(_catalog(catalog_parquet))
        self._by_id = {p["article_id"]: p for p in self.catalog}
        self.state: MutableMapping[str, Any] = state if state is not None else {}
        for key in ("users", "carts", "orders", "recent", "events"):
            self.state.setdefault(key, {}) if key != "events" else self.state.setdefault(key, [])
        self._complementary = self._load_complementary()

    @staticmethod
    @lru_cache(maxsize=1)
    def _load_complementary() -> dict[str, list[str]]:
        mapping = _resolve_repo_path("configs/class_mapping.yaml")
        try:
            import yaml
            config = yaml.safe_load(mapping.read_text(encoding="utf-8"))
            return config.get("outfit_complementary_groups", _COMPLEMENTARY_FALLBACK)
        except (ImportError, OSError, ValueError):
            return _COMPLEMENTARY_FALLBACK

    @staticmethod
    def _age_bucket(age: int) -> str:
        return "16-22" if age <= 22 else "23-30" if age <= 30 else "31-45" if age <= 45 else "46+"

    @staticmethod
    def _scored(product: dict[str, Any], score: float, source: str,
                explanation: str) -> dict[str, Any]:
        return {
            "article_id": product["article_id"], "prod_name": str(product.get("prod_name", "")),
            "product_type_name": str(product.get("product_type_name", "")),
            "colour_group_name": str(product.get("colour_group_name", "")),
            "detector_class": str(product.get("detector_class", "other")),
            "price": float(product.get("price", product.get("item_price", 0)) or 0),
            "image_rel_path": str(product.get("image_rel_path", "")),
            "final_score": round(score, 4), "visual_similarity": round(score, 4),
            "metric_similarity": None, "personalization_score": None,
            "candidate_sources": [source], "explanation": explanation,
            "graphical_appearance_name": str(product.get("graphical_appearance_name", "")),
            "index_group_name": str(product.get("index_group_name", "")),
        }

    def get_health(self) -> dict[str, Any]:
        return {"status": "alive", "version": "mock-1.0", "mode": "offline_mock"}

    def get_ready(self) -> dict[str, Any]:
        return {"ready": True, "version": "mock-1.0", "catalog_items_count": len(self.catalog),
                "dependencies": {name: {"status": "mock"} for name in
                                 ("postgres", "qdrant", "redis", "kafka", "models")}}

    def register(self, username: str, password: str, age: int) -> dict[str, Any]:
        username = username.strip()
        if not username or not password or not isinstance(age, int) or not 16 <= age <= 120:
            raise FashionAPIError("Cần tên đăng nhập, mật khẩu và tuổi hợp lệ (16–120).")
        users = self.state["users"]
        if username in users:
            raise FashionAPIError("Tên đăng nhập đã tồn tại.")
        user_id = str(uuid.uuid4())
        user = {"user_id": user_id, "username": username,
                "customer_id": f"demo_{uuid.uuid4().hex[:12]}", "age": age,
                "age_bucket": self._age_bucket(age), "access_token": f"mock_{uuid.uuid4().hex}"}
        users[username] = {"profile": user, "password_digest":
                           hashlib.sha256((user_id + password).encode()).hexdigest()}
        return dict(user)

    def login(self, username: str, password: str) -> dict[str, Any]:
        entry = self.state["users"].get(username.strip())
        if not entry or entry["password_digest"] != hashlib.sha256(
                (entry["profile"]["user_id"] + password).encode()).hexdigest():
            raise FashionAPIError("Tên đăng nhập hoặc mật khẩu không đúng.")
        return dict(entry["profile"])

    def list_products(self, page: int = 1, page_size: int = 24, detector_class: str | None = None,
                      colour_group_name: str | None = None, search: str | None = None,
                      sort_by: str = "popular") -> dict[str, Any]:
        if page < 1 or page_size < 1:
            raise FashionAPIError("Trang và số sản phẩm mỗi trang phải lớn hơn 0.")
        items = self.catalog
        if detector_class:
            items = [p for p in items if p.get("detector_class") == detector_class]
        if colour_group_name:
            items = [p for p in items if p.get("colour_group_name") == colour_group_name]
        if search:
            words = search.casefold().strip()
            items = [p for p in items if words in str(p.get("prod_name", "")).casefold()
                     or words in str(p.get("product_type_name", "")).casefold()]
        if sort_by == "price_asc":
            items = sorted(items, key=lambda p: float(p.get("price", 0)))
        elif sort_by == "price_desc":
            items = sorted(items, key=lambda p: float(p.get("price", 0)), reverse=True)
        elif sort_by == "trending":
            items = sorted(items, key=lambda p: float(p.get("item_trend_ratio", 0)), reverse=True)
        else:
            items = sorted(items, key=lambda p: float(p.get("item_sales_1w", 0)), reverse=True)
        start = (page - 1) * page_size
        return {"items": [self._scored(p, 0.0, "catalog", "Catalog item") |
                           {"detail_desc": p.get("detail_desc", ""),
                            "item_sales_1w": int(p.get("item_sales_1w", 0) or 0)}
                           for p in items[start:start + page_size]],
                "total": len(items), "page": page, "page_size": page_size,
                "filters": {"detector_classes": sorted({str(p.get("detector_class", "")) for p in self.catalog}),
                            "colours": sorted({str(p.get("colour_group_name", "")) for p in self.catalog})}}

    def get_product_detail(self, article_id: str) -> dict[str, Any]:
        product = self._by_id.get(normalize_article_id(article_id))
        if product is None:
            raise FashionAPIError("Không tìm thấy sản phẩm.")
        return dict(product)

    def _customer_for(self, user_id: str) -> str:
        for entry in self.state["users"].values():
            if entry["profile"]["user_id"] == user_id:
                return entry["profile"]["customer_id"]
        raise FashionAPIError("Phiên đăng nhập không hợp lệ.")

    def get_cart(self, user_id: str) -> dict[str, Any]:
        self._customer_for(user_id)
        items = []
        for aid, qty in self.state["carts"].get(user_id, {}).items():
            p = self._by_id[aid]
            unit = float(p.get("price", p.get("item_price", 0)) or 0)
            items.append({"article_id": aid, "prod_name": str(p.get("prod_name", "")),
                          "detector_class": p.get("detector_class", "other"),
                          "colour_group_name": p.get("colour_group_name", ""),
                          "image_rel_path": p.get("image_rel_path", ""), "quantity": qty,
                          "unit_price": unit, "subtotal": round(unit * qty, 4)})
        return {"user_id": user_id, "items": items, "total_items": sum(i["quantity"] for i in items),
                "total_amount": round(sum(i["subtotal"] for i in items), 4)}

    def add_to_cart(self, user_id: str, article_id: str, quantity: int = 1) -> dict[str, Any]:
        cid = self._customer_for(user_id)
        aid = normalize_article_id(article_id)
        if aid not in self._by_id or quantity < 1:
            raise FashionAPIError("Sản phẩm hoặc số lượng không hợp lệ.")
        cart = self.state["carts"].setdefault(user_id, {})
        cart[aid] = cart.get(aid, 0) + quantity
        self.record_event(cid, aid, "add_to_cart", price=float(self._by_id[aid].get("price", 0)))
        return self.get_cart(user_id)

    def remove_from_cart(self, user_id: str, article_id: str) -> dict[str, Any]:
        self._customer_for(user_id)
        self.state["carts"].setdefault(user_id, {}).pop(normalize_article_id(article_id), None)
        return self.get_cart(user_id)

    def create_order(self, user_id: str, sales_channel_id: int = 2) -> dict[str, Any]:
        cid = self._customer_for(user_id)
        if sales_channel_id not in (1, 2):
            raise FashionAPIError("Kênh bán hàng phải là 1 hoặc 2.")
        cart = self.get_cart(user_id)
        if not cart["items"]:
            raise FashionAPIError("Giỏ hàng đang trống.")
        order = {"order_id": str(uuid.uuid4()), "user_id": user_id,
                 "total_amount": cart["total_amount"], "sales_channel_id": sales_channel_id,
                 "status": "PAID", "created_at": _utc_now(), "items": [dict(i) for i in cart["items"]]}
        self.state["orders"].setdefault(user_id, []).insert(0, order)
        self.state["carts"][user_id] = {}
        for item in order["items"]:
            self.record_event(cid, item["article_id"], "purchase",
                              price=item["unit_price"], sales_channel_id=sales_channel_id)
        return dict(order)

    def list_orders(self, user_id: str) -> dict[str, Any]:
        self._customer_for(user_id)
        return {"user_id": user_id, "orders": list(self.state["orders"].get(user_id, []))}

    def _recent(self, customer_id: str) -> list[str]:
        return list(self.state["recent"].get(customer_id, []))

    def visual_search(self, image_bytes: bytes | None = None, filename: str = "query.jpg",
                      text_query: str | None = None, alpha: float = 0.75,
                      detector_class: str | None = None, colour_group_name: str | None = None,
                      customer_id: str | None = None, top_k: int = 12, box_id: int | None = None,
                      enable_detection: bool = True, enable_stage35: bool = True,
                      enable_personalization: bool = True) -> dict[str, Any]:
        start = time.perf_counter()
        if not image_bytes and not (text_query or "").strip():
            raise FashionAPIError("Hãy tải ảnh hoặc nhập từ khóa tìm kiếm.")
        if not 0 <= alpha <= 1 or not 1 <= top_k <= 50:
            raise FashionAPIError("alpha phải từ 0 đến 1; top_k phải từ 1 đến 50.")
        detections = ([{"box_id": 0, "detector_class": "top", "confidence": 0.94,
                        "bbox_xyxy": [0.08, 0.08, 0.55, 0.55]},
                       {"box_id": 1, "detector_class": "pants", "confidence": 0.90,
                        "bbox_xyxy": [0.25, 0.47, 0.8, 0.95]}]
                      if image_bytes and enable_detection else [])
        selected = box_id if box_id in (0, 1) and detections else (0 if detections else None)
        chosen_class = detector_class or (detections[selected]["detector_class"] if selected is not None else None)
        words = (text_query or "").casefold().split()
        recent = self._recent(customer_id) if customer_id else []

        def rank(p: dict[str, Any]) -> float:
            haystack = f"{p.get('prod_name', '')} {p.get('product_type_name', '')} {p.get('colour_group_name', '')}".casefold()
            lexical = sum(word in haystack for word in words) * 0.08
            recency = 0.06 if enable_personalization and any(
                self._by_id.get(aid, {}).get("product_type_name") == p.get("product_type_name")
                for aid in recent[:5]) else 0.0
            return float(p.get("item_sales_1w", 0) or 0) / 1000 + lexical + recency

        candidates = [p for p in self.catalog if (not chosen_class or p.get("detector_class") == chosen_class)
                      and (not colour_group_name or p.get("colour_group_name") == colour_group_name)]
        if not candidates:
            candidates = [p for p in self.catalog if not colour_group_name or p.get("colour_group_name") == colour_group_name]
        if not candidates:
            candidates = self.catalog
        ranked = sorted(candidates, key=rank, reverse=True)[:top_k]
        results = [self._scored(p, rank(p), "mock_visual", "Mock search: catalog + text / class filters")
                   for p in ranked]
        if enable_stage35:
            for item in results:
                item["metric_similarity"] = item["visual_similarity"]
        if enable_personalization and customer_id and recent:
            for item in results:
                item["personalization_score"] = 0.06 if self._by_id.get(recent[0], {}).get(
                    "product_type_name") == item["product_type_name"] else 0.0
        first = ranked[0] if ranked else {}
        attrs = {"product_type": {"label": str(first.get("product_type_name", "Unknown")), "confidence": 0.75},
                 "colour": {"label": str(first.get("colour_group_name", "Unknown")), "confidence": 0.72},
                 "pattern": {"label": str(first.get("graphical_appearance_name", "Solid")), "confidence": 0.70},
                 "index_group": {"label": str(first.get("index_group_name", "Unknown")), "confidence": 0.68}}
        return {"customer_id": customer_id, "selected_box_id": selected, "detections": detections,
                "results": results, "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "predicted_attributes": attrs}

    def recommend(self, customer_id: str, top_k: int = 12,
                  age_bucket: str | None = None) -> dict[str, Any]:
        start = time.perf_counter()
        if not 1 <= top_k <= 50:
            raise FashionAPIError("top_k phải từ 1 đến 50.")
        recent = self._recent(customer_id)
        recent_products = [self._by_id[aid] for aid in recent[:10] if aid in self._by_id]

        def rank(p: dict[str, Any]) -> float:
            base = float(p.get("item_sales_1w", 0) or 0) / 1000
            affinity = sum(0.20 if q.get("product_type_name") == p.get("product_type_name") else
                           0.10 if q.get("colour_group_name") == p.get("colour_group_name") else 0
                           for q in recent_products[:5])
            return base + affinity

        products = sorted((p for p in self.catalog if p["article_id"] not in recent[:5]),
                          key=rank, reverse=True)[:top_k]
        items = [self._scored(p, rank(p), "mock_session_affinity" if recent else "mock_catalog_popular",
                              "Mock session affinity" if recent else "Mock catalog popularity")
                 for p in products]
        return {"customer_id": customer_id, "recent_session_items": recent[:15],
                "recommendations": items, "latency_ms": round((time.perf_counter() - start) * 1000, 2)}

    def get_outfit(self, article_id: str, top_k: int = 6) -> list[dict[str, Any]]:
        base = self.get_product_detail(article_id)
        allowed = self._complementary.get(base.get("detector_class"),
                                          [c for c in _CLASSES if c != base.get("detector_class")])
        allowed = [c for c in allowed if c != base.get("detector_class")]
        items = [p for p in self.catalog if p.get("detector_class") in allowed
                 and p["article_id"] != base["article_id"]]
        items.sort(key=lambda p: (p.get("colour_group_name") == base.get("colour_group_name"),
                                  float(p.get("item_sales_1w", 0) or 0)), reverse=True)
        counts: dict[str, int] = {}
        output = []
        for p in items:
            garment_class = str(p.get("detector_class"))
            if counts.get(garment_class, 0) >= 2:
                continue
            counts[garment_class] = counts.get(garment_class, 0) + 1
            output.append(self._scored(p, 0.65, "outfit_rule_fallback",
                                       f"Mock outfit: {base.get('detector_class')} + {garment_class}"))
            if len(output) >= top_k:
                break
        return output

    def record_event(self, customer_id: str, article_id: str, event_type: str,
                     price: float = 0.0, sales_channel_id: int = 2,
                     dwell_time_ms: int | None = None) -> dict[str, Any]:
        payload = _event(customer_id, article_id, event_type, price, sales_channel_id, dwell_time_ms)
        self.state["events"].append(payload)
        recent = self.state["recent"].setdefault(customer_id, [])
        recent.insert(0, payload["article_id"])
        del recent[50:]
        return {"status": "accepted", "event_id": payload["event_id"],
                "customer_id": customer_id, "article_id": payload["article_id"],
                "event_type": event_type, "persisted_redis": False,
                "deduplicated_new": True, "published_kafka": False}

    def get_streaming_metrics(self) -> dict[str, Any]:
        return {"status": "no_live_stream_yet", "redis_connected": False,
                "trend_version": None, "kpi": {}, "trending_15m": []}
