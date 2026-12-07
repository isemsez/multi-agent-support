"""orders-service: order lookup and cancellation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse
from pydantic import AliasChoices, Field

from mocks.common import (
    AdminGuard,
    AdminSettings,
    ChaosRegistry,
    Clock,
    ErrorBody,
    JsonStateStore,
    Metrics,
    RedisKeyValue,
    StoredResponse,
    admin_router,
    install_error_handler,
)
from mocks.common.idempotency import (
    IdempotencyExecutor,
    IdempotencyStore,
    UnavailableIdempotency,
    request_hash,
)
from mocks.orders_service.book import OrderBook
from mocks.orders_service.models import CancelOrderRequest, CancelOrderResponse, Order

SERVICE_NAME = "orders-service"
DEFAULT_PORT = 8001
SEED_PATH = Path("data/seed/orders.json")

CustomerHeader = Annotated[
    str | None,
    Header(alias="X-Customer-Id", description="Customer the order must belong to"),
]
IdempotencyKeyHeader = Annotated[str | None, Header(alias="Idempotency-Key")]

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorBody, "description": "Missing Idempotency-Key or X-Customer-Id"},
    404: {"model": ErrorBody, "description": "Order not found or belongs to another customer"},
    409: {"model": ErrorBody, "description": "Order cannot be cancelled, or idempotency conflict"},
    503: {
        "model": ErrorBody,
        "description": "Idempotency storage unavailable, or injected failure",
    },
    422: {"description": "Validation error"},
}


class OrdersServiceSettings(AdminSettings):
    port: int = Field(
        default=DEFAULT_PORT, validation_alias=AliasChoices("ORDERS_SERVICE_PORT", "PORT")
    )


def create_app(
    settings: OrdersServiceSettings | None = None,
    *,
    book: OrderBook | None = None,
    idempotency: IdempotencyExecutor | None = None,
    chaos: ChaosRegistry | None = None,
) -> FastAPI:
    settings = settings or OrdersServiceSettings()
    clock = Clock.from_iso(settings.now_override)
    book = book or OrderBook.open(
        JsonStateStore(settings.state_dir / "orders_state.json"), SEED_PATH, clock
    )
    metrics = Metrics(SERVICE_NAME)
    chaos = chaos or ChaosRegistry()
    chaos.report_to(metrics.hit)
    redis = RedisKeyValue(settings.redis_url) if settings.redis_url else None
    if idempotency is None:
        idempotency = IdempotencyStore(redis, SERVICE_NAME) if redis else UnavailableIdempotency()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        if redis is not None:
            await redis.close()

    app = FastAPI(title=SERVICE_NAME, version="1.0.0", lifespan=lifespan)
    install_error_handler(app)
    metrics.install(app)
    app.include_router(admin_router(chaos, AdminGuard(settings), book.reset))

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "service": SERVICE_NAME}

    @app.get(
        "/orders/{order_id}",
        response_model=Order,
        response_model_exclude_none=True,
        operation_id="get_order",
        responses=ERROR_RESPONSES,
    )
    async def get_order(order_id: str, x_customer_id: CustomerHeader = None) -> Order:
        await chaos.apply("get_order", order_id)
        return book.get(order_id, x_customer_id)

    @app.post(
        "/orders/{order_id}/cancel",
        response_model=CancelOrderResponse,
        responses=ERROR_RESPONSES,
        operation_id="cancel_order",
    )
    async def cancel_order(
        order_id: str,
        payload: CancelOrderRequest,
        x_customer_id: CustomerHeader = None,
        idempotency_key: IdempotencyKeyHeader = None,
    ) -> JSONResponse:
        await chaos.apply("cancel_order", order_id)

        async def handler() -> StoredResponse:
            order = book.get(order_id, x_customer_id)
            result = book.cancel(order)
            return StoredResponse(200, result.model_dump(mode="json"))

        stored = await idempotency.execute(
            idempotency_key,
            request_hash(
                {"order_id": order_id, "customer_id": x_customer_id, "body": payload.model_dump()}
            ),
            handler,
        )
        return JSONResponse(
            status_code=stored.status_code,
            content=stored.body,
            headers={"Idempotency-Replayed": "true" if stored.replayed else "false"},
        )

    return app
