"""Контрактные тесты на свойствах: сгенерированные запросы против документа OpenAPI каждого сервиса.

Каждый тест смешивает вход из схемы с валидными идентификаторами из семян, поэтому
проверки доходят и до путей успеха, и до путей ошибок. Кейс проваливается, когда
сервис отвечает 5xx или телом, не совпадающим с задокументированной схемой ответа.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import schemathesis
from fastapi import FastAPI
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.helpers import CUSTOMERS, ORDER_IDS, MockApps

pytestmark = pytest.mark.contract

CASES = 30

Prepare = Callable[[Any, str, str, bool], None]


def run_contract(app: FastAPI, path: str, method: str, prepare: Prepare) -> None:
    schema = schemathesis.openapi.from_asgi("/openapi.json", app=app)
    operation = schema[path][method]

    @settings(
        max_examples=CASES,
        deadline=None,
        database=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    )
    @given(
        case=operation.as_strategy(),
        order_id=st.sampled_from(ORDER_IDS),
        customer=st.sampled_from(CUSTOMERS),
        with_key=st.booleans(),
    )
    def check(case: Any, order_id: str, customer: str, with_key: bool) -> None:
        prepare(case, order_id, customer, with_key)
        response = case.call(base_url="http://test")
        assert response.status_code < 500, response.text
        operation.validate_response(response)

    check()


def fill(
    case: Any,
    order_id: str,
    customer: str,
    with_key: bool,
    *,
    with_path: bool = True,
    body: dict[str, Any] | None = None,
) -> None:
    if with_path:
        case.path_parameters = {"order_id": order_id}
    headers = dict(case.headers or {})
    headers["X-Customer-Id"] = customer
    if with_key:
        headers["Idempotency-Key"] = f"contract-{order_id}-{customer}"
    case.headers = headers
    if body is not None:
        case.body = body


def test_orders_contract(mock_apps: MockApps) -> None:
    app = mock_apps.orders()
    run_contract(app, "/orders/{order_id}", "GET", fill)
    run_contract(
        app,
        "/orders/{order_id}/cancel",
        "POST",
        lambda case, order_id, customer, with_key: fill(
            case, order_id, customer, with_key, body={"reason": "contract test"}
        ),
    )


def test_refunds_contract(mock_apps: MockApps) -> None:
    app = mock_apps.refunds(orders_app=mock_apps.orders())
    run_contract(
        app,
        "/refunds/eligibility",
        "POST",
        lambda case, order_id, customer, with_key: fill(
            case,
            order_id,
            customer,
            False,
            with_path=False,
            body={"order_id": order_id, "reason": "contract", "amount": 100.0},
        ),
    )
    run_contract(
        app,
        "/refunds",
        "POST",
        lambda case, order_id, customer, with_key: fill(
            case,
            order_id,
            customer,
            with_key,
            with_path=False,
            body={"order_id": order_id, "reason": "contract", "amount": 100.0},
        ),
    )
