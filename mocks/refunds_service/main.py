"""refunds-service: refund eligibility and creation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import httpx2
from fastapi import Depends, FastAPI, Header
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
    ServiceError,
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
from mocks.refunds_service.ledger import RefundLedger
from mocks.refunds_service.models import (
    CreateRefundRequest,
    EligibilityRequest,
    EligibilityResponse,
    Refund,
    ServiceSettings,
)
from mocks.refunds_service.policy import evaluate
from mocks.refunds_service.upstream import OrdersUpstream

SERVICE_NAME = "refunds-service"
DEFAULT_PORT = 8002
SEED_PATH = Path("data/seed/refunds.json")

CustomerHeader = Annotated[
    str | None,
    Header(alias="X-Customer-Id", description="Customer the order must belong to"),
]
IdempotencyKeyHeader = Annotated[str | None, Header(alias="Idempotency-Key")]

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorBody, "description": "Missing Idempotency-Key or X-Customer-Id"},
    404: {"model": ErrorBody, "description": "Order not found or belongs to another customer"},
    409: {"model": ErrorBody, "description": "Idempotency conflict or repeat refund"},
    422: {"model": ErrorBody, "description": "Refund not allowed for this order or amount"},
    502: {"model": ErrorBody, "description": "orders-service answered with an error"},
    503: {
        "model": ErrorBody,
        "description": "Storage or upstream unavailable, or injected failure",
    },
}


class RefundsServiceSettings(AdminSettings):
    port: int = Field(
        default=DEFAULT_PORT, validation_alias=AliasChoices("REFUNDS_SERVICE_PORT", "PORT")
    )
    orders_service_url: str = Field(
        default="http://localhost:8001",
        validation_alias=AliasChoices("MOCK_ORDERS_SERVICE_URL", "ORDERS_SERVICE_URL"),
    )
    # Return window in days. 14 is policy v2, 30 is policy v1.
    refund_window_days: int = Field(
        default=14, ge=0, validation_alias=AliasChoices("REFUND_WINDOW_DAYS")
    )


def create_app(
    settings: RefundsServiceSettings | None = None,
    *,
    ledger: RefundLedger | None = None,
    chaos: ChaosRegistry | None = None,
    idempotency: IdempotencyExecutor | None = None,
    upstream: OrdersUpstream | None = None,
) -> FastAPI:
    settings = settings or RefundsServiceSettings()
    clock = Clock.from_iso(settings.now_override)
    ledger = ledger or RefundLedger.open(
        JsonStateStore(settings.state_dir / "refunds_state.json"), SEED_PATH, clock
    )
    metrics = Metrics(SERVICE_NAME)
    chaos = chaos or ChaosRegistry()
    chaos.report_to(metrics.hit)
    redis = RedisKeyValue(settings.redis_url) if settings.redis_url else None
    if idempotency is None:
        idempotency = IdempotencyStore(redis, SERVICE_NAME) if redis else UnavailableIdempotency()
    client: httpx2.AsyncClient | None = None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal client
        if upstream is None and client is None:
            client = httpx2.AsyncClient(
                base_url=settings.orders_service_url, timeout=httpx2.Timeout(5.0)
            )
        try:
            yield
        finally:
            if client is not None:
                await client.aclose()
            if redis is not None:
                await redis.close()

    app = FastAPI(title=SERVICE_NAME, version="1.0.0", lifespan=lifespan)
    install_error_handler(app)
    metrics.install(app)
    guard = AdminGuard(settings)
    app.include_router(admin_router(chaos, guard, ledger.reset))

    def orders() -> OrdersUpstream:
        nonlocal client
        if upstream is not None:
            return upstream
        if client is None:
            client = httpx2.AsyncClient(
                base_url=settings.orders_service_url, timeout=httpx2.Timeout(5.0)
            )
        return OrdersUpstream(client)

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "service": SERVICE_NAME}

    @app.put("/admin/settings", response_model=ServiceSettings, dependencies=[Depends(guard)])
    async def update_settings(payload: ServiceSettings) -> ServiceSettings:
        settings.refund_window_days = payload.refund_window_days
        return ServiceSettings(refund_window_days=settings.refund_window_days)

    @app.get("/admin/settings", response_model=ServiceSettings, dependencies=[Depends(guard)])
    async def get_settings() -> ServiceSettings:
        return ServiceSettings(refund_window_days=settings.refund_window_days)

    @app.post(
        "/refunds/eligibility",
        response_model=EligibilityResponse,
        responses=ERROR_RESPONSES,
        operation_id="check_eligibility",
    )
    async def check_eligibility(
        payload: EligibilityRequest, x_customer_id: CustomerHeader = None
    ) -> EligibilityResponse:
        await chaos.apply("check_eligibility", payload.order_id)
        order = await orders().get_order(payload.order_id, x_customer_id)
        return evaluate(order, ledger.has(order.id), settings.refund_window_days, clock)

    @app.post(
        "/refunds",
        response_model=Refund,
        status_code=201,
        responses=ERROR_RESPONSES,
        operation_id="create_refund",
    )
    async def create_refund(
        payload: CreateRefundRequest,
        x_customer_id: CustomerHeader = None,
        idempotency_key: IdempotencyKeyHeader = None,
    ) -> JSONResponse:
        await chaos.apply("create_refund", payload.order_id)

        async def handler() -> StoredResponse:
            order = await orders().get_order(payload.order_id, x_customer_id)
            verdict = evaluate(order, ledger.has(order.id), settings.refund_window_days, clock)
            if verdict.code == "ALREADY_REFUNDED":
                # A repeat is a conflict with what was already done, not a refusal of policy.
                raise ServiceError(409, "ALREADY_REFUNDED", "The order already has a refund")
            if not verdict.eligible:
                raise ServiceError(422, "NOT_ELIGIBLE", f"Refund is not allowed: {verdict.code}")
            if payload.amount > verdict.max_amount:
                raise ServiceError(
                    422,
                    "AMOUNT_EXCEEDS_MAX",
                    f"At most {verdict.max_amount} {order.currency} can be refunded",
                )
            refund = ledger.create(order, payload.amount)
            return StoredResponse(201, refund.model_dump(mode="json"))

        stored = await idempotency.execute(
            idempotency_key,
            request_hash({"body": payload.model_dump(), "customer_id": x_customer_id}),
            handler,
        )
        return JSONResponse(
            status_code=stored.status_code,
            content=stored.body,
            headers={"Idempotency-Replayed": "true" if stored.replayed else "false"},
        )

    return app
