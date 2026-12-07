"""API and domain models of the orders service."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

OrderStatus = Literal["processing", "shipped", "delivered", "cancelled"]


class OrderItem(BaseModel):
    sku: str
    title: str
    qty: int = Field(ge=1)
    price: float = Field(ge=0)


class Order(BaseModel):
    id: str
    customer_id: str
    status: OrderStatus
    items: list[OrderItem]
    currency: str = "RUB"
    total_amount: float
    paid_amount: float
    created_at: datetime
    delivered_at: datetime | None = None
    cancelled_at: datetime | None = None


class CancelOrderRequest(BaseModel):
    reason: str | None = None


class CancelOrderResponse(BaseModel):
    order_id: str
    status: OrderStatus
    cancelled_at: datetime
