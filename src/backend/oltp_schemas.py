"""Pydantic request/response schemas for E-Commerce ACID OLTP REST API (`WP-6` Batch 6A).

Matches exact API contracts in Section 4.7 of `member2_wp6_backend_serving_brief.md`
so that Member 3's Streamlit frontend integrates without contract drift.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)
    age: int | None = Field(default=25, ge=1, le=120)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class AuthResponse(BaseModel):
    user_id: str
    username: str
    customer_id: str
    age: int | None = None
    age_bucket: str
    access_token: str


class AddCartItemRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    article_id: str = Field(..., min_length=1)
    quantity: int = Field(default=1, ge=1, le=99)


class UpdateCartItemRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    quantity: int = Field(..., ge=0, le=99)


class CartItemResponse(BaseModel):
    article_id: str
    prod_name: str
    detector_class: str
    colour_group_name: str
    image_rel_path: str
    quantity: int
    unit_price: float
    subtotal: float


class CartResponse(BaseModel):
    user_id: str
    items: list[CartItemResponse] = Field(default_factory=list)
    total_items: int = 0
    total_amount: float = 0.0


class CreateOrderRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    sales_channel_id: Literal[1, 2] = 2


class OrderItemResponse(BaseModel):
    article_id: str
    prod_name: str
    detector_class: str
    colour_group_name: str
    image_rel_path: str
    quantity: int
    unit_price: float
    subtotal: float


class OrderResponse(BaseModel):
    order_id: str
    user_id: str
    total_amount: float
    sales_channel_id: int
    status: str
    created_at: str
    items: list[OrderItemResponse] = Field(default_factory=list)


class OrdersListResponse(BaseModel):
    user_id: str
    orders: list[OrderResponse] = Field(default_factory=list)
