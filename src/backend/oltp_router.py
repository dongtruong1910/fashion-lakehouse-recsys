"""FastAPI Router for E-Commerce ACID OLTP API (`/api/v1/auth`, `/products`, `/cart`, `/orders`).

Implements all 8 OLTP endpoints from Section 4.7 of `member2_wp6_backend_serving_brief.md`.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from src.backend.db_postgres import (
    DuplicateUsernameError,
    EmptyCartError,
    InvalidCredentialsError,
    PostgresOLTPStore,
    UserNotFoundError,
)
from src.backend.oltp_schemas import (
    AddCartItemRequest,
    AuthResponse,
    CartResponse,
    CreateOrderRequest,
    LoginRequest,
    OrderResponse,
    OrdersListResponse,
    RegisterRequest,
    UpdateCartItemRequest,
)
from src.utils.id_utils import normalize_article_id

router = APIRouter(prefix="/api/v1", tags=["ecommerce-oltp"])


def _get_pg_db(request: Request) -> PostgresOLTPStore:
    db = getattr(request.app.state, "pg_db", None)
    if db is None:
        db = PostgresOLTPStore()
        request.app.state.pg_db = db
    return db


def _get_catalog(request: Request) -> Any:
    cat = getattr(request.app.state, "catalog_store", None)
    if cat is None:
        from src.backend.catalog_store import CatalogMemoryStore

        cat = CatalogMemoryStore()
        if cat.item_features_path.exists():
            cat.load()
        request.app.state.catalog_store = cat
    return cat


def _get_event_service(request: Request) -> Any | None:
    return getattr(request.app.state, "event_service", None)


@router.post("/auth/register", response_model=AuthResponse, status_code=201)
def register_endpoint(payload: RegisterRequest, request: Request) -> AuthResponse:
    db = _get_pg_db(request)
    try:
        res = db.register_user(
            username=payload.username,
            password=payload.password,
            age=payload.age,
        )
    except DuplicateUsernameError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"PostgreSQL error during register: {exc}") from exc

    event_svc = _get_event_service(request)
    if event_svc is not None and hasattr(event_svc, "sync_user_profile"):
        try:
            event_svc.sync_user_profile(
                customer_id=res["customer_id"],
                age=res.get("age"),
                age_bucket=res.get("age_bucket"),
            )
        except Exception:
            pass
    return AuthResponse(**res)


@router.post("/auth/login", response_model=AuthResponse, status_code=200)
def login_endpoint(payload: LoginRequest, request: Request) -> AuthResponse:
    db = _get_pg_db(request)
    try:
        res = db.authenticate_user(username=payload.username, password=payload.password)
    except InvalidCredentialsError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"PostgreSQL error during login: {exc}") from exc

    event_svc = _get_event_service(request)
    if event_svc is not None and hasattr(event_svc, "sync_user_profile"):
        try:
            event_svc.sync_user_profile(
                customer_id=res["customer_id"],
                age=res.get("age"),
                age_bucket=res.get("age_bucket"),
            )
        except Exception:
            pass
    return AuthResponse(**res)


@router.get("/products")
def list_products_endpoint(
    request: Request,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
    detector_class: str | None = Query(default=None),
    colour_group_name: str | None = Query(default=None),
    index_group_name: str | None = Query(default=None),
    search: str | None = Query(default=None),
    sort_by: str = Query(default="popular"),
) -> dict[str, Any]:
    catalog = _get_catalog(request)
    return catalog.search_products(
        page=page,
        page_size=page_size,
        detector_class=detector_class,
        colour_group_name=colour_group_name,
        index_group_name=index_group_name,
        search=search,
        sort_by=sort_by,
    )


@router.get("/products/{article_id}")
def get_product_detail_endpoint(article_id: str, request: Request) -> dict[str, Any]:
    try:
        norm_aid = normalize_article_id(article_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    catalog = _get_catalog(request)
    detail = catalog.get_product_detail(norm_aid)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Product '{norm_aid}' not found.")
    return detail


@router.get("/cart", response_model=CartResponse)
def get_cart_endpoint(
    request: Request,
    user_id: str = Query(..., min_length=1),
) -> CartResponse:
    db = _get_pg_db(request)
    catalog = _get_catalog(request)
    try:
        cart = db.get_cart(user_id=user_id, catalog_store=catalog)
        return CartResponse(**cart)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"PostgreSQL error reading cart: {exc}") from exc


@router.post("/cart/items", response_model=CartResponse)
def add_cart_item_endpoint(payload: AddCartItemRequest, request: Request) -> CartResponse:
    db = _get_pg_db(request)
    catalog = _get_catalog(request)
    try:
        norm_aid = normalize_article_id(payload.article_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    item_meta = catalog.get_item(norm_aid)
    if catalog.is_loaded and item_meta is None:
        raise HTTPException(status_code=404, detail=f"Product '{norm_aid}' not found.")
    unit_price = float((item_meta or {}).get("item_price", 0.0))

    try:
        cart, customer_id = db.upsert_cart_item(
            user_id=payload.user_id,
            article_id=norm_aid,
            quantity=payload.quantity,
            unit_price=unit_price,
            catalog_store=catalog,
        )
    except UserNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"PostgreSQL error updating cart: {exc}") from exc

    event_svc = _get_event_service(request)
    if event_svc is not None:
        try:
            event_svc.emit_ui_event(
                customer_id=customer_id,
                article_id=norm_aid,
                event_type="add_to_cart",
                price=unit_price,
                sales_channel_id=2,
            )
        except Exception:
            pass

    return CartResponse(**cart)


@router.patch("/cart/items/{article_id}", response_model=CartResponse)
def update_cart_item_endpoint(
    article_id: str,
    payload: UpdateCartItemRequest,
    request: Request,
) -> CartResponse:
    db = _get_pg_db(request)
    catalog = _get_catalog(request)
    try:
        norm_aid = normalize_article_id(article_id)
        cart = db.set_cart_item_quantity(
            user_id=payload.user_id,
            article_id=norm_aid,
            quantity=payload.quantity,
            catalog_store=catalog,
        )
        return CartResponse(**cart)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"PostgreSQL error updating cart item: {exc}") from exc


@router.delete("/cart/items/{article_id}", response_model=CartResponse)
def delete_cart_item_endpoint(
    article_id: str,
    request: Request,
    user_id: str = Query(..., min_length=1),
) -> CartResponse:
    db = _get_pg_db(request)
    catalog = _get_catalog(request)
    try:
        norm_aid = normalize_article_id(article_id)
        cart = db.remove_cart_item(user_id=user_id, article_id=norm_aid, catalog_store=catalog)
        return CartResponse(**cart)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"PostgreSQL error deleting cart item: {exc}") from exc


@router.post("/orders", response_model=OrderResponse, status_code=201)
def create_order_endpoint(payload: CreateOrderRequest, request: Request) -> OrderResponse:
    db = _get_pg_db(request)
    catalog = _get_catalog(request)
    try:
        order_dict, customer_id = db.create_order_from_cart(
            user_id=payload.user_id,
            sales_channel_id=payload.sales_channel_id,
            catalog_store=catalog,
        )
    except EmptyCartError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UserNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"PostgreSQL error creating order: {exc}") from exc

    # Emit purchase events strictly AFTER ACID commit succeeds
    event_svc = _get_event_service(request)
    if event_svc is not None:
        for item in order_dict.get("items", []):
            try:
                event_svc.emit_ui_event(
                    customer_id=customer_id,
                    article_id=item["article_id"],
                    event_type="purchase",
                    price=float(item["unit_price"]),
                    sales_channel_id=payload.sales_channel_id,
                )
            except Exception:
                pass

    return OrderResponse(**order_dict)


@router.get("/orders", response_model=OrdersListResponse)
def list_orders_endpoint(
    request: Request,
    user_id: str = Query(..., min_length=1),
) -> OrdersListResponse:
    db = _get_pg_db(request)
    catalog = _get_catalog(request)
    try:
        res = db.list_orders(user_id=user_id, catalog_store=catalog)
        return OrdersListResponse(**res)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"PostgreSQL error listing orders: {exc}") from exc
