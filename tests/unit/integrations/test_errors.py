"""Соответствие сбоев сервисов кодам ошибок инструментов."""

from __future__ import annotations

from typing import get_args

import pytest

from app.integrations.errors import CUSTOMER_WORDS, ToolError, ToolErrorCode, classify

CASES = [
    ("orders.get_order", 404, "ORDER_NOT_FOUND", ("ORDER_NOT_FOUND", False)),
    ("orders.get_order", 400, "CUSTOMER_ID_REQUIRED", ("INVALID_INPUT", False)),
    ("orders.get_order", 422, None, ("INVALID_INPUT", False)),
    ("orders.cancel_order", 409, "ALREADY_CANCELLED", ("NOT_CANCELLABLE", False)),
    ("orders.cancel_order", 409, "NOT_CANCELLABLE", ("NOT_CANCELLABLE", False)),
    ("orders.cancel_order", 409, "REQUEST_IN_PROGRESS", ("CONFLICT", True)),
    ("orders.cancel_order", 409, "IDEMPOTENCY_KEY_REUSED", ("CONFLICT", False)),
    ("orders.cancel_order", 503, "IDEMPOTENCY_UNAVAILABLE", ("SERVICE_UNAVAILABLE", True)),
    ("refunds.check_eligibility", 502, "ORDERS_SERVICE_UNAVAILABLE", ("SERVICE_UNAVAILABLE", True)),
    ("refunds.create_refund", 409, "ALREADY_REFUNDED", ("CONFLICT", False)),
    ("refunds.create_refund", 422, "NOT_ELIGIBLE", ("NOT_ELIGIBLE", False)),
    ("refunds.create_refund", 429, None, ("RATE_LIMITED", True)),
    ("refunds.create_refund", 500, None, ("SERVICE_UNAVAILABLE", True)),
    ("refunds.create_refund", 408, None, ("SERVICE_UNAVAILABLE", True)),
]


@pytest.mark.parametrize(("tool", "status", "code", "expected"), CASES)
def test_classification(tool: str, status: int, code: str | None, expected: tuple) -> None:
    assert classify(tool, status, code) == expected


def test_every_code_has_a_wording_for_the_customer() -> None:
    assert set(CUSTOMER_WORDS) == set(get_args(ToolErrorCode))
    assert all(words.endswith(".") for words in CUSTOMER_WORDS.values())


def test_a_tool_error_carries_what_happened() -> None:
    error = ToolError(
        "ORDER_NOT_FOUND", tool="orders.get_order", detail="HTTP 404", status_code=404
    )

    assert error.code == "ORDER_NOT_FOUND"
    assert error.transient is False
    assert error.status_code == 404
    assert "Заказ" in error.customer_message
    assert error.to_dict() == {
        "code": "ORDER_NOT_FOUND",
        "tool": "orders.get_order",
        "detail": "HTTP 404",
        "transient": False,
    }
