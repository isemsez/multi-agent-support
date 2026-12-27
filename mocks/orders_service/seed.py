"""Данные семени. Возраст отсчитывается от часов, поэтому у демо ничего не истекает."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from mocks.common.clock import Clock
from mocks.orders_service.models import Order, OrderItem, OrderStatus


class SeedOrder(BaseModel):
    id: str
    customer_id: str
    status: OrderStatus
    items: list[OrderItem]
    currency: str = "RUB"
    paid_amount: float
    created_days_ago: float
    delivered_days_ago: float | None = None
    cancelled_days_ago: float | None = None

    def to_order(self, clock: Clock) -> Order:
        return Order(
            id=self.id,
            customer_id=self.customer_id,
            status=self.status,
            items=self.items,
            currency=self.currency,
            total_amount=round(sum(item.qty * item.price for item in self.items), 2),
            paid_amount=self.paid_amount,
            created_at=clock.days_ago(self.created_days_ago),
            delivered_at=(
                clock.days_ago(self.delivered_days_ago)
                if self.delivered_days_ago is not None
                else None
            ),
            cancelled_at=(
                clock.days_ago(self.cancelled_days_ago)
                if self.cancelled_days_ago is not None
                else None
            ),
        )


class SeedFile(BaseModel):
    orders: list[SeedOrder]


def load_orders(seed_path: Path, clock: Clock) -> dict[str, Order]:
    seed = SeedFile.model_validate_json(seed_path.read_text(encoding="utf-8"))
    return {seed_order.id: seed_order.to_order(clock) for seed_order in seed.orders}
