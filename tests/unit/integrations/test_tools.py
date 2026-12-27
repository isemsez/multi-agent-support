"""Обёртки инструментов против настоящих mock-сервисов
внутри процесса и против скриптованного транспорта."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

import httpx2
import pytest

from app.integrations.errors import CUSTOMER_WORDS, ToolError
from app.integrations.resilience import Resilience, ToolCallRecord
from app.integrations.tools import EligibilityInfo, SupportTools, idempotency_key
from mocks.common import ChaosRegistry, ChaosRule
from tests.helpers import ANYA, BORIS, VERA, MockApps, ServiceRouter, no_sleep

ORDERS_URL, REFUNDS_URL = "http://localhost:8001", "http://localhost:8002"
ORDER_JSON = {
    "id": "ORD-1001",
    "customer_id": ANYA,
    "status": "delivered",
    "items": [
        {"sku": "SNK-RUN-42", "title": "Кроссовки беговые, р. 42", "qty": 1, "price": 7990.0}
    ],
    "total_amount": 7990.0,
    "paid_amount": 7990.0,
    "created_at": "2026-05-23T10:00:00+00:00",
    "currency": "RUB",
    "delivered_at": "2026-05-27T10:00:00+00:00",
}


def refund(tools: SupportTools, order_id: str, customer: str, key: str, amount: float) -> Any:
    return tools.create_refund(
        order_id, customer_id=customer, amount=amount, reason="Брак", idempotency_key=key
    )


class Services:
    """Mock-сервисы, инструменты над ними и то, что прошло по сети."""

    def __init__(self, mock_apps: MockApps) -> None:
        self.orders_chaos, self.refunds_chaos = ChaosRegistry(), ChaosRegistry()
        orders = mock_apps.orders(chaos=self.orders_chaos)
        refunds = mock_apps.refunds(orders_app=orders, chaos=self.refunds_chaos)
        self.requests: list[str] = []
        self.records: list[ToolCallRecord] = []
        self._router = ServiceRouter(orders, refunds, self.requests)
        self._resilience = Resilience(on_call=self.records.append, sleep=no_sleep)
        self._created: list[SupportTools] = []
        self.tools = self.make_tools()

    def make_tools(self, **options: Any) -> SupportTools:
        tools = SupportTools(
            ORDERS_URL,
            REFUNDS_URL,
            transport=self._router,
            resilience=self._resilience,
            **options,
        )
        self._created.append(tools)
        return tools

    async def close(self) -> None:
        for tools in self._created:
            await tools.close()


@pytest.fixture
async def services(mock_apps: MockApps) -> AsyncIterator[Services]:
    state = Services(mock_apps)
    yield state
    await state.close()


async def test_an_order_of_the_customer_is_read(services: Services) -> None:
    order = await services.tools.get_order(" ORD-1001 ", customer_id=ANYA)

    assert (order.order_id, order.customer_id, order.status) == ("ORD-1001", ANYA, "delivered")
    assert (order.paid_amount, order.currency) == (7990.0, "RUB")
    assert [item.title for item in order.items] == ["Кроссовки беговые, р. 42"]
    # По имени поля, а не по псевдониму сервиса.
    assert order.model_dump()["order_id"] == "ORD-1001"
    assert services.requests == ["GET /orders/ORD-1001"]


async def test_a_foreign_order_is_not_found(services: Services) -> None:
    with pytest.raises(ToolError) as error:
        await services.tools.get_order("ORD-1001", customer_id=BORIS)

    assert error.value.code == "ORDER_NOT_FOUND"
    assert error.value.status_code == 404
    assert error.value.transient is False
    assert error.value.customer_message == CUSTOMER_WORDS["ORDER_NOT_FOUND"]


@pytest.mark.parametrize("order_id", ["", "x", "a" * 33, "ORD 1001", "'; DROP TABLE orders; --"])
async def test_an_order_id_outside_the_pattern_is_refused_locally(
    services: Services, order_id: str
) -> None:
    with pytest.raises(ToolError) as error:
        await services.tools.get_order(order_id, customer_id=ANYA)

    assert error.value.code == "INVALID_INPUT"
    assert services.requests == []


async def test_eligibility_reports_the_ceiling_and_the_policy(services: Services) -> None:
    eligibility = await services.tools.check_eligibility("ORD-1001", customer_id=ANYA)

    assert eligibility == EligibilityInfo(
        order_id="ORD-1001",
        eligible=True,
        code="OK",
        max_amount=7990.0,
        currency="RUB",
        policy_ref="refund_policy:window_days=14",
    )


async def test_a_closed_return_window_is_reported(services: Services) -> None:
    eligibility = await services.tools.check_eligibility("ORD-1002", customer_id=ANYA)

    assert (eligibility.eligible, eligibility.code, eligibility.max_amount) == (
        False,
        "RETURN_WINDOW_CLOSED",
        0.0,
    )


async def test_a_refund_is_replayed_under_the_same_key(services: Services) -> None:
    key = idempotency_key("conv-1", "sc-1", "create_refund")

    first = await refund(services.tools, "ORD-1001", ANYA, key, amount=7990.0)
    second = await refund(services.tools, "ORD-1001", ANYA, key, amount=7990.0)

    assert (first.action, first.status, first.amount, first.currency) == (
        "create_refund",
        "created",
        7990.0,
        "RUB",
    )
    assert first.reference is not None
    assert second.reference == first.reference
    assert first.simulated is False
    assert services.requests == ["POST /refunds", "POST /refunds"]


async def test_a_second_refund_under_another_key_is_a_conflict(services: Services) -> None:
    await refund(services.tools, "ORD-1006", BORIS, "key-1", amount=1000.0)

    with pytest.raises(ToolError) as error:
        await refund(services.tools, "ORD-1006", BORIS, "key-2", amount=1000.0)

    # Один возврат на заказ, каковы бы ни были ключи: диалог, открытый дважды, не задвоит его.
    assert (error.value.code, error.value.status_code, error.value.transient) == (
        "CONFLICT",
        409,
        False,
    )


async def test_an_ineligible_refund_is_refused_by_the_service(services: Services) -> None:
    # Окно возврата заказа ORD-1002 закрылось шесть дней назад.
    with pytest.raises(ToolError) as error:
        await refund(services.tools, "ORD-1002", ANYA, "key-1", amount=4590.0)

    assert (error.value.code, error.value.status_code, error.value.transient) == (
        "NOT_ELIGIBLE",
        422,
        False,
    )
    assert services.requests == ["POST /refunds"]


async def test_a_refund_above_the_ceiling_is_refused(services: Services) -> None:
    with pytest.raises(ToolError) as error:
        await refund(services.tools, "ORD-1001", ANYA, "key-1", amount=8000.0)

    assert error.value.code == "NOT_ELIGIBLE"
    assert "AMOUNT_EXCEEDS_MAX" in error.value.detail


async def test_an_order_in_processing_is_cancelled_once(services: Services) -> None:
    key = idempotency_key("conv", "sc", "cancel_order")
    first = await services.tools.cancel_order("ORD-1003", customer_id=ANYA, idempotency_key=key)

    assert (first.action, first.order_id, first.status) == ("cancel_order", "ORD-1003", "cancelled")
    assert first.performed_at is not None

    with pytest.raises(ToolError) as error:
        await services.tools.cancel_order(
            "ORD-1003", customer_id=ANYA, idempotency_key="another-key"
        )
    assert error.value.code == "NOT_CANCELLABLE"


async def test_a_delivered_order_cannot_be_cancelled(services: Services) -> None:
    with pytest.raises(ToolError) as error:
        await services.tools.cancel_order("ORD-1001", customer_id=ANYA, idempotency_key="key")

    assert error.value.code == "NOT_CANCELLABLE"


async def test_injected_failures_are_retried_and_the_refund_is_created_once(
    services: Services,
) -> None:
    services.refunds_chaos.replace([ChaosRule(target="create_refund", mode="error", times=2)])

    result = await refund(
        services.tools, "ORD-1009", VERA, idempotency_key("conv-1", "sc-3", "create_refund"), 6840.0
    )

    assert result.status == "created"
    assert services.records[-1].attempts == 3
    assert services.requests == ["POST /refunds"] * 3
    with pytest.raises(ToolError) as error:
        await refund(services.tools, "ORD-1009", VERA, "other-key", 6840.0)
    assert error.value.code == "CONFLICT"


async def test_a_service_that_stays_down_is_reported_as_unavailable(services: Services) -> None:
    services.refunds_chaos.replace([ChaosRule(target="check_eligibility", mode="error")])

    with pytest.raises(ToolError) as error:
        await services.tools.check_eligibility("ORD-1001", customer_id=ANYA)

    assert (error.value.code, error.value.transient) == ("SERVICE_UNAVAILABLE", True)
    assert services.requests == ["POST /refunds/eligibility"] * 3
    assert services.records[-1].attempts == 3


async def test_the_breaker_stops_calling_a_service_that_keeps_failing(services: Services) -> None:
    services.orders_chaos.replace([ChaosRule(target="get_order", mode="error")])

    # Каждый вызов — одна неудача для автомата защиты; пятый его размыкает.
    for _ in range(5):
        with pytest.raises(ToolError):
            await services.tools.get_order("ORD-1001", customer_id=ANYA)
    sent = len(services.requests)

    with pytest.raises(ToolError) as error:
        await services.tools.get_order("ORD-1001", customer_id=ANYA)

    assert error.value.detail == "circuit is open"
    assert len(services.requests) == sent
    assert services.records[-1].attempts == 0


async def test_dry_run_shows_the_action_without_executing_it(services: Services) -> None:
    dry = services.make_tools(dry_run=True)

    cancelled = await dry.cancel_order("ORD-1003", customer_id=ANYA, idempotency_key="key")
    refunded = await refund(dry, "ORD-1001", ANYA, "key", amount=7990.0)
    order = await dry.get_order("ORD-1003", customer_id=ANYA)

    assert (cancelled.simulated, cancelled.status) == (True, "cancelled")
    assert (refunded.simulated, refunded.status, refunded.amount) == (True, "created", 7990.0)
    # Чтения остаются настоящими, поэтому прогон тени судит кандидата по настоящим данным.
    assert order.status == "processing"
    assert services.requests == ["GET /orders/ORD-1003"]


def test_the_idempotency_key_is_stable_and_scoped() -> None:
    key = idempotency_key("conv", "sc", "create_refund")

    assert key == idempotency_key("conv", "sc", "create_refund")
    assert UUID(key).version == 5
    assert (
        len(
            {
                key,
                idempotency_key("conv", "sc", "cancel_order"),
                idempotency_key("conv", "other", "create_refund"),
                idempotency_key("other", "sc", "create_refund"),
            }
        )
        == 4
    )


class Scripted(httpx2.AsyncBaseTransport):
    """Отвечает на запросы по порядку ответом или исключением."""

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self.answers: deque[httpx2.Response | Exception] = deque()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        answer = self.answers.popleft()
        if isinstance(answer, Exception):
            raise answer
        return answer


def answer(status: int, payload: dict[str, Any] | None) -> httpx2.Response:
    if payload is None:
        return httpx2.Response(
            status, content=b"<html>bad gateway</html>", headers={"content-type": "text/html"}
        )
    return httpx2.Response(status, json=payload)


@pytest.fixture
async def scripted() -> AsyncIterator[tuple[SupportTools, Scripted]]:
    transport = Scripted()
    tools = SupportTools(
        ORDERS_URL, REFUNDS_URL, transport=transport, resilience=Resilience(sleep=no_sleep)
    )
    yield tools, transport
    await tools.close()


async def test_a_timeout_is_an_unavailable_service(scripted: tuple[SupportTools, Scripted]) -> None:
    tools, transport = scripted
    transport.answers.extend([httpx2.ReadTimeout("slow")] * 3)

    with pytest.raises(ToolError) as error:
        await tools.get_order("ORD-1001", customer_id=ANYA)

    # Тайм-аут — временный сбой: все попытки делаются, прежде чем клиент о нём узнает.
    assert (error.value.code, error.value.transient) == ("SERVICE_UNAVAILABLE", True)
    assert error.value.detail == "timeout"
    assert len(transport.requests) == 3


async def test_a_lost_connection_is_an_unavailable_service(
    scripted: tuple[SupportTools, Scripted],
) -> None:
    tools, transport = scripted
    transport.answers.extend(
        [httpx2.ConnectError("refused"), httpx2.ConnectError("refused"), answer(200, ORDER_JSON)]
    )

    order = await tools.get_order("ORD-1001", customer_id=ANYA)

    assert order.order_id == "ORD-1001"
    assert len(transport.requests) == 3


async def test_an_unreadable_body_is_an_unavailable_service(
    scripted: tuple[SupportTools, Scripted],
) -> None:
    tools, transport = scripted
    transport.answers.extend([answer(200, None)] * 3)

    with pytest.raises(ToolError) as error:
        await tools.get_order("ORD-1001", customer_id=ANYA)

    assert (error.value.code, error.value.transient) == ("SERVICE_UNAVAILABLE", True)
    assert error.value.detail == "unreadable response"
    assert len(transport.requests) == 3


async def test_the_customer_travels_in_a_header(scripted: tuple[SupportTools, Scripted]) -> None:
    tools, transport = scripted
    transport.answers.append(answer(200, ORDER_JSON))

    await tools.get_order("ORD-1001", customer_id=ANYA)

    request = transport.requests[0]
    assert str(request.url) == f"{ORDERS_URL}/orders/ORD-1001"
    assert request.headers["X-Customer-Id"] == ANYA


async def test_a_refund_sends_its_key_and_terms(scripted: tuple[SupportTools, Scripted]) -> None:
    tools, transport = scripted
    transport.answers.append(
        answer(
            201,
            {
                "id": "ref-1",
                "order_id": "ORD-1001",
                "amount": 2500.0,
                "currency": "RUB",
                "created_at": "2026-06-01T12:00:00+00:00",
            },
        )
    )

    result = await tools.create_refund(
        "ORD-1001", customer_id=ANYA, amount=2500.0, reason="Брак", idempotency_key="key-7"
    )

    request = transport.requests[0]
    assert str(request.url) == f"{REFUNDS_URL}/refunds"
    assert request.headers["Idempotency-Key"] == "key-7"
    assert request.headers["X-Customer-Id"] == ANYA
    assert json.loads(request.content) == {
        "order_id": "ORD-1001",
        "reason": "Брак",
        "amount": 2500.0,
    }
    assert (result.reference, result.amount) == ("ref-1", 2500.0)
