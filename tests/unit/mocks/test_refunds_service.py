"""refunds-service: правила права на возврат, создание, инварианты, сбои вышестоящих сервисов."""

from __future__ import annotations

from typing import Any

import pytest

from mocks.common import JsonStateStore, ServiceError
from mocks.refunds_service.ledger import RefundLedger
from mocks.refunds_service.main import SEED_PATH as REFUNDS_SEED
from mocks.refunds_service.upstream import OrdersUpstream
from tests.helpers import ADMIN_TOKEN, ANYA, BORIS, GLEB, VERA, MockApps, asgi_client

ELIGIBILITY_CASES = [
    # заказ, клиент, дни окна, право на возврат, код, максимальная сумма
    ("ORD-1001", ANYA, 14, True, "OK", 7990.0),
    ("ORD-1002", ANYA, 14, False, "RETURN_WINDOW_CLOSED", 0.0),
    ("ORD-1002", ANYA, 30, True, "OK", 4590.0),
    ("ORD-1010", VERA, 14, True, "OK", 3590.0),
    ("ORD-1011", VERA, 14, False, "RETURN_WINDOW_CLOSED", 0.0),
    ("ORD-1005", BORIS, 14, False, "ORDER_NOT_DELIVERED", 0.0),
    ("ORD-1008", BORIS, 14, False, "ORDER_NOT_DELIVERED", 0.0),
    ("ORD-1004", ANYA, 14, False, "ALREADY_REFUNDED", 0.0),
]


async def eligibility(client: Any, order_id: str, customer: str) -> Any:
    return await client.post(
        "/refunds/eligibility", json={"order_id": order_id}, headers={"X-Customer-Id": customer}
    )


@pytest.mark.parametrize(
    ("order_id", "customer", "window", "eligible", "code", "max_amount"), ELIGIBILITY_CASES
)
async def test_eligibility_rules(
    mock_apps: MockApps,
    order_id: str,
    customer: str,
    window: int,
    eligible: bool,
    code: str,
    max_amount: float,
) -> None:
    app = mock_apps.refunds(orders_app=mock_apps.orders(), refund_window_days=window)
    async with asgi_client(app) as client:
        response = await eligibility(client, order_id, customer)

    assert response.status_code == 200
    body = response.json()
    assert body["eligible"] is eligible
    assert body["code"] == code
    assert body["max_amount"] == max_amount
    assert body["currency"] == "RUB"


@pytest.mark.parametrize(
    ("customer", "status", "error_code"),
    [("cust_boris", 404, "ORDER_NOT_FOUND"), (None, 400, "CUSTOMER_ID_REQUIRED")],
)
async def test_foreign_order_and_missing_header(
    mock_apps: MockApps, customer: str | None, status: int, error_code: str
) -> None:
    app = mock_apps.refunds(orders_app=mock_apps.orders())
    headers = {} if customer is None else {"X-Customer-Id": customer}
    async with asgi_client(app) as client:
        response = await client.post(
            "/refunds/eligibility", json={"order_id": "ORD-1001"}, headers=headers
        )

    assert response.status_code == status
    assert response.json()["code"] == error_code


async def test_window_setting_follows_the_active_policy(mock_apps: MockApps) -> None:
    app = mock_apps.refunds(orders_app=mock_apps.orders())
    async with asgi_client(app) as client:
        before = await eligibility(client, "ORD-1002", ANYA)
        changed = await client.put(
            "/admin/settings",
            json={"refund_window_days": 30},
            headers={"X-Admin-Token": ADMIN_TOKEN},
        )
        after = await eligibility(client, "ORD-1002", ANYA)

    assert before.json()["code"] == "RETURN_WINDOW_CLOSED"
    assert changed.status_code == 200
    assert after.json()["eligible"] is True


async def test_create_refund_and_replay(mock_apps: MockApps) -> None:
    app = mock_apps.refunds(orders_app=mock_apps.orders())
    headers = {"X-Customer-Id": ANYA, "Idempotency-Key": "key-1"}
    body = {"order_id": "ORD-1001", "reason": "Не подошёл размер", "amount": 7990.0}
    async with asgi_client(app) as client:
        first = await client.post("/refunds", json=body, headers=headers)
        second = await client.post("/refunds", json=body, headers=headers)

    assert first.status_code == 201
    assert first.json()["order_id"] == "ORD-1001"
    assert first.headers["Idempotency-Replayed"] == "false"
    assert second.json() == first.json()
    assert second.headers["Idempotency-Replayed"] == "true"


async def test_second_refund_with_a_new_key_is_rejected(mock_apps: MockApps) -> None:
    app = mock_apps.refunds(orders_app=mock_apps.orders())
    async with asgi_client(app) as client:
        await client.post(
            "/refunds",
            json={"order_id": "ORD-1001", "reason": "a", "amount": 1000.0},
            headers={"X-Customer-Id": ANYA, "Idempotency-Key": "k1"},
        )
        response = await client.post(
            "/refunds",
            json={"order_id": "ORD-1001", "reason": "a", "amount": 1000.0},
            headers={"X-Customer-Id": ANYA, "Idempotency-Key": "k2"},
        )

    # Один возврат на заказ, каковы бы ни были ключи: повтор — конфликт с уже сделанным.
    assert response.status_code == 409
    assert response.json()["code"] == "ALREADY_REFUNDED"


@pytest.mark.parametrize(
    ("body", "error_code"),
    [
        ({"order_id": "ORD-1002", "reason": "late", "amount": 100.0}, "NOT_ELIGIBLE"),
        ({"order_id": "ORD-1001", "reason": "too much", "amount": 8000.0}, "AMOUNT_EXCEEDS_MAX"),
    ],
)
async def test_refund_that_breaks_the_rules_is_rejected(
    mock_apps: MockApps, body: dict[str, Any], error_code: str
) -> None:
    app = mock_apps.refunds(orders_app=mock_apps.orders())
    async with asgi_client(app) as client:
        response = await client.post(
            "/refunds", json=body, headers={"X-Customer-Id": ANYA, "Idempotency-Key": "k1"}
        )

    assert response.status_code == 422
    assert response.json()["code"] == error_code


async def test_key_is_required(mock_apps: MockApps) -> None:
    app = mock_apps.refunds(orders_app=mock_apps.orders())
    body = {"order_id": "ORD-1001", "reason": "a", "amount": 100.0}
    async with asgi_client(app) as client:
        response = await client.post("/refunds", json=body, headers={"X-Customer-Id": ANYA})

    assert response.status_code == 400
    assert response.json()["code"] == "IDEMPOTENCY_KEY_REQUIRED"


async def test_unavailable_orders_service_is_reported(mock_apps: MockApps) -> None:
    # Порт 1 на localhost сразу отклоняет соединения.
    app = mock_apps.refunds(orders_service_url="http://127.0.0.1:1")
    async with asgi_client(app) as client:
        response = await client.post(
            "/refunds/eligibility", json={"order_id": "ORD-1001"}, headers={"X-Customer-Id": ANYA}
        )

    assert response.status_code == 503
    assert response.json()["code"] == "ORDERS_SERVICE_UNAVAILABLE"


async def test_chaos_timeout_then_retry_replays(mock_apps: MockApps) -> None:
    app = mock_apps.refunds(orders_app=mock_apps.orders())
    headers = {"X-Customer-Id": ANYA, "Idempotency-Key": "key-1"}
    body = {"order_id": "ORD-1001", "reason": "Не подошёл размер", "amount": 7990.0}
    async with asgi_client(app) as client:
        await client.post(
            "/chaos",
            json={"rules": [{"target": "create_refund", "mode": "timeout", "times": 1}]},
            headers={"X-Admin-Token": ADMIN_TOKEN},
        )
        first = await client.post("/refunds", json=body, headers=headers)
        second = await client.post("/refunds", json=body, headers=headers)

    assert first.status_code == 201
    assert second.headers["Idempotency-Replayed"] == "true"


async def test_ledger_refuses_a_second_refund_directly(mock_apps: MockApps) -> None:
    # Защита в глубину: вызывающий, обходящий проверку
    # права на возврат, всё равно не создаст два возврата.
    async with asgi_client(mock_apps.orders()) as orders_client:
        order = await OrdersUpstream(orders_client).get_order("ORD-1015", GLEB)
    ledger = RefundLedger.open(
        JsonStateStore(mock_apps.state_dir / "refunds_state.json"), REFUNDS_SEED, mock_apps.clock
    )

    ledger.create(order, 100.0)
    with pytest.raises(ServiceError) as error:
        ledger.create(order, 100.0)

    assert error.value.code == "ALREADY_REFUNDED"
