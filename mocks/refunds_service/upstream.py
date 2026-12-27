"""Обращается к orders-service по HTTP и переводит его контракт ошибок в наш."""

from __future__ import annotations

import httpx2

from mocks.common.errors import ServiceError
from mocks.orders_service.models import Order

CUSTOMER_ID_REQUIRED = ServiceError(400, "CUSTOMER_ID_REQUIRED", "X-Customer-Id header is required")
ORDER_NOT_FOUND = ServiceError(404, "ORDER_NOT_FOUND", "Order not found")
ORDERS_UNAVAILABLE = ServiceError(
    503, "ORDERS_SERVICE_UNAVAILABLE", "orders-service is unavailable"
)


class OrdersUpstream:
    def __init__(self, client: httpx2.AsyncClient) -> None:
        self._client = client

    async def get_order(self, order_id: str, customer_id: str | None) -> Order:
        if not customer_id:
            raise CUSTOMER_ID_REQUIRED
        try:
            response = await self._client.get(
                f"/orders/{order_id}", headers={"X-Customer-Id": customer_id}
            )
        except httpx2.HTTPError:
            raise ORDERS_UNAVAILABLE from None
        if response.status_code == 200:
            try:
                return Order.model_validate(response.json())
            except ValueError:
                raise ServiceError(
                    502, "UPSTREAM_BAD_RESPONSE", "orders-service returned invalid data"
                ) from None
        if response.status_code == 404:
            raise ORDER_NOT_FOUND
        raise ServiceError(502, "UPSTREAM_ERROR", f"orders-service answered {response.status_code}")
