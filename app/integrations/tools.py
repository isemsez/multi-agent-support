"""Четыре инструмента, которые могут вызывать агенты. До сервисов не доходит ничего другого."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, cast
from uuid import NAMESPACE_URL, uuid5

import httpx2
from pydantic import BaseModel, ConfigDict, Field

from app.integrations.clients.orders_client.api.default import cancel_order, get_order
from app.integrations.clients.orders_client.client import Client as OrdersClient
from app.integrations.clients.orders_client.models import (
    CancelOrderRequest,
    CancelOrderResponse,
    Order,
)
from app.integrations.clients.refunds_client.api.default import check_eligibility, create_refund
from app.integrations.clients.refunds_client.client import Client as RefundsClient
from app.integrations.clients.refunds_client.models import (
    CreateRefundRequest,
    EligibilityRequest,
    EligibilityResponse,
    Refund,
)
from app.integrations.errors import ToolError, classify
from app.integrations.resilience import Resilience, ResiliencePolicy

#: Номера заказов трудно угадать: именно это делает поиск по идентификатору непрактичным.
ORDER_ID = re.compile(r"^[A-Za-z0-9-]{3,32}$")
IDEMPOTENCY_NAMESPACE = uuid5(NAMESPACE_URL, "support-bot")
DETAIL_LENGTH = 200

GET_ORDER = "orders.get_order"
CANCEL_ORDER = "orders.cancel_order"
CHECK_ELIGIBILITY = "refunds.check_eligibility"
CREATE_REFUND = "refunds.create_refund"


class OrderItemInfo(BaseModel):
    sku: str
    title: str
    qty: int
    price: float


class OrderInfo(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    order_id: str = Field(alias="id")
    customer_id: str
    status: str
    items: list[OrderItemInfo]
    total_amount: float
    paid_amount: float
    currency: str = "RUB"
    created_at: datetime
    delivered_at: datetime | None = None
    cancelled_at: datetime | None = None


class EligibilityInfo(BaseModel):
    order_id: str
    eligible: bool
    code: str
    max_amount: float
    currency: str
    policy_ref: str


class ActionResult(BaseModel):
    action: Literal["cancel_order", "create_refund"]
    order_id: str
    status: str
    performed_at: datetime
    amount: float | None = None
    currency: str | None = None
    reference: str | None = None
    #: Прогон тени показывает, что сделало бы действие; ничего не выполнено.
    simulated: bool = False


class Reply(Protocol):
    """Что обёртке нужно от сгенерированного `Response`: статус, заголовки и разобранное тело."""

    status_code: int
    headers: httpx2.Headers
    parsed: Any


def idempotency_key(conversation_id: str, scenario_id: str, action: str) -> str:
    """Один ключ на действие сценария: повтор возвращает
    сохранённый ответ и не даёт действию сработать дважды."""
    return str(uuid5(IDEMPOTENCY_NAMESPACE, f"{conversation_id}:{scenario_id}:{action}"))


def checked_order_id(tool: str, order_id: str) -> str:
    order_id = order_id.strip()
    if not ORDER_ID.fullmatch(order_id):
        raise ToolError("INVALID_INPUT", tool=tool, detail=f"bad order id {order_id!r}")
    return order_id


def utc_now() -> datetime:
    return datetime.now(UTC)


class SupportTools:
    """Заказы и возвраты — через повторы, автомат защиты и единый словарь ошибок."""

    def __init__(
        self,
        orders_url: str,
        refunds_url: str,
        *,
        policy: ResiliencePolicy | None = None,
        resilience: Resilience | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
        dry_run: bool = False,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self._policy = policy or ResiliencePolicy()
        self._resilience = resilience or Resilience(self._policy)
        self.dry_run = dry_run
        self._now = now
        self._orders = OrdersClient(base_url=orders_url, timeout=self._policy.timeout())
        self._refunds = RefundsClient(base_url=refunds_url, timeout=self._policy.timeout())
        if transport is not None:
            self._orders.set_async_httpx_client(
                httpx2.AsyncClient(
                    base_url=orders_url, timeout=self._policy.timeout(), transport=transport
                )
            )
            self._refunds.set_async_httpx_client(
                httpx2.AsyncClient(
                    base_url=refunds_url, timeout=self._policy.timeout(), transport=transport
                )
            )

    async def get_order(self, order_id: str, *, customer_id: str) -> OrderInfo:
        """Только чтение. Чужой заказ возвращается как «не найден»."""
        order_id = checked_order_id(GET_ORDER, order_id)
        return await self._send(
            GET_ORDER,
            lambda: get_order.asyncio_detailed(
                order_id, client=self._orders, x_customer_id=customer_id
            ),
            _order,
        )

    async def cancel_order(
        self,
        order_id: str,
        *,
        customer_id: str,
        idempotency_key: str,
        reason: str | None = None,
    ) -> ActionResult:
        """Необратимое. Исполнитель вызывает его только после проверок инварианта I1."""
        order_id = checked_order_id(CANCEL_ORDER, order_id)
        if self.dry_run:
            return ActionResult(
                action="cancel_order",
                order_id=order_id,
                status="cancelled",
                performed_at=self._now(),
                simulated=True,
            )
        body = CancelOrderRequest(reason=reason) if reason else CancelOrderRequest()
        return await self._send(
            CANCEL_ORDER,
            lambda: cancel_order.asyncio_detailed(
                order_id,
                client=self._orders,
                body=body,
                x_customer_id=customer_id,
                idempotency_key=idempotency_key,
            ),
            _cancellation,
        )

    async def check_eligibility(
        self,
        order_id: str,
        *,
        customer_id: str,
        reason: str | None = None,
        amount: float | None = None,
    ) -> EligibilityInfo:
        """Только чтение. Сервис возвратов читает заказ сам, передавая того же клиента."""
        order_id = checked_order_id(CHECK_ELIGIBILITY, order_id)
        return await self._send(
            CHECK_ELIGIBILITY,
            lambda: check_eligibility.asyncio_detailed(
                body=EligibilityRequest(order_id=order_id, reason=reason, amount=amount),
                client=self._refunds,
                x_customer_id=customer_id,
            ),
            lambda reply: _eligibility(order_id, reply),
        )

    async def create_refund(
        self,
        order_id: str,
        *,
        customer_id: str,
        amount: float,
        reason: str,
        idempotency_key: str,
    ) -> ActionResult:
        """Необратимое. Исполнитель вызывает его только после проверок инварианта I1."""
        order_id = checked_order_id(CREATE_REFUND, order_id)
        if self.dry_run:
            return ActionResult(
                action="create_refund",
                order_id=order_id,
                status="created",
                amount=amount,
                performed_at=self._now(),
                simulated=True,
            )
        return await self._send(
            CREATE_REFUND,
            lambda: create_refund.asyncio_detailed(
                body=CreateRefundRequest(order_id=order_id, reason=reason, amount=amount),
                client=self._refunds,
                x_customer_id=customer_id,
                idempotency_key=idempotency_key,
            ),
            _refund_created,
        )

    async def close(self) -> None:
        await self._orders.get_async_httpx_client().aclose()
        await self._refunds.get_async_httpx_client().aclose()

    async def _send[T](
        self, tool: str, request: Callable[[], Awaitable[object]], parse: Callable[[Reply], T]
    ) -> T:
        """Один вызов инструмента через повторы и автомат защиты;
        транспортные ошибки становятся ошибками инструментов."""

        async def attempt() -> T:
            try:
                # Ответ оценивается внутри повторяемого вызова: 503 тоже заслуживает повтора.
                return parse(cast(Reply, await request()))
            except httpx2.TimeoutException as error:
                raise _unavailable(tool, "timeout") from error
            except httpx2.HTTPError as error:
                raise _unavailable(tool, type(error).__name__) from error
            except ValueError as error:
                # Тело, которое сгенерированный клиент не может
                # прочитать, равнозначно отсутствию ответа.
                raise _unavailable(tool, "unreadable response") from error

        return await self._resilience.call(tool, attempt)


def _order(reply: Reply) -> OrderInfo:
    if reply.status_code == 200 and isinstance(reply.parsed, Order):
        return OrderInfo.model_validate(reply.parsed.to_dict())
    raise _tool_error(GET_ORDER, reply)


def _cancellation(reply: Reply) -> ActionResult:
    if reply.status_code == 200 and isinstance(reply.parsed, CancelOrderResponse):
        return ActionResult(
            action="cancel_order",
            order_id=reply.parsed.order_id,
            status=str(reply.parsed.status.value),
            performed_at=reply.parsed.cancelled_at,
        )
    raise _tool_error(CANCEL_ORDER, reply)


def _eligibility(order_id: str, reply: Reply) -> EligibilityInfo:
    if reply.status_code == 200 and isinstance(reply.parsed, EligibilityResponse):
        return EligibilityInfo.model_validate({"order_id": order_id, **reply.parsed.to_dict()})
    raise _tool_error(CHECK_ELIGIBILITY, reply)


def _refund_created(reply: Reply) -> ActionResult:
    if reply.status_code == 201 and isinstance(reply.parsed, Refund):
        return ActionResult(
            action="create_refund",
            order_id=reply.parsed.order_id,
            status="created",
            performed_at=reply.parsed.created_at,
            amount=reply.parsed.amount,
            currency=reply.parsed.currency,
            reference=reply.parsed.id,
        )
    raise _tool_error(CREATE_REFUND, reply)


def _unavailable(tool: str, detail: str) -> ToolError:
    return ToolError("SERVICE_UNAVAILABLE", tool=tool, detail=detail, transient=True)


def _tool_error(tool: str, reply: Reply) -> ToolError:
    status = int(reply.status_code)
    code = getattr(reply.parsed, "code", None) or reply.headers.get("X-Error-Code")
    message = getattr(reply.parsed, "message", "")
    error_code, transient = classify(tool, status, code)
    return ToolError(
        error_code,
        tool=tool,
        detail=f"HTTP {status} {code or ''} {message}".strip()[:DETAIL_LENGTH],
        transient=transient,
        status_code=status,
    )
