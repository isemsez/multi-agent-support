"""Хранилище заказов: JSON-файл, при сбросе восстанавливается из семени."""

from __future__ import annotations

from pathlib import Path

from mocks.common.clock import Clock
from mocks.common.errors import ServiceError
from mocks.common.storage import JsonStateStore
from mocks.orders_service.models import CancelOrderResponse, Order
from mocks.orders_service.seed import load_orders


class OrderBook:
    def __init__(
        self, orders: dict[str, Order], store: JsonStateStore, seed_path: Path, clock: Clock
    ) -> None:
        self._orders = orders
        self._store = store
        self._seed_path = seed_path
        self._clock = clock

    @classmethod
    def open(cls, store: JsonStateStore, seed_path: Path, clock: Clock) -> OrderBook:
        """Загрузить сохранённое состояние, а если его ещё нет — семя."""
        data = store.load()
        if data is not None:
            orders = {row["id"]: Order.model_validate(row) for row in data["orders"]}
        else:
            orders = load_orders(seed_path, clock)
        book = cls(orders, store, seed_path, clock)
        book.save()
        return book

    def reset(self) -> None:
        self._orders = load_orders(self._seed_path, self._clock)
        self.save()

    def save(self) -> None:
        self._store.save(
            {"orders": [order.model_dump(mode="json") for order in self._orders.values()]}
        )

    def get(self, order_id: str, customer_id: str | None) -> Order:
        if not customer_id:
            raise ServiceError(400, "CUSTOMER_ID_REQUIRED", "X-Customer-Id header is required")
        order = self._orders.get(order_id)
        # Чужой заказ сообщается точно так же, как отсутствующий.
        if order is None or order.customer_id != customer_id:
            raise ServiceError(404, "ORDER_NOT_FOUND", "Order not found")
        return order

    def cancel(self, order: Order) -> CancelOrderResponse:
        if order.status == "cancelled":
            raise ServiceError(409, "ALREADY_CANCELLED", "Order is already cancelled")
        if order.status != "processing":
            raise ServiceError(
                409, "NOT_CANCELLABLE", "Only orders that are still in processing can be cancelled"
            )
        order.status = "cancelled"
        order.cancelled_at = self._clock.now()
        self.save()
        return CancelOrderResponse(
            order_id=order.id, status=order.status, cancelled_at=order.cancelled_at
        )
