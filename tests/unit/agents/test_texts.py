"""The fixed texts of the bot."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.guardrails.action_policy import fingerprint
from app.integrations.errors import ToolError
from app.integrations.tools import ActionResult, EligibilityInfo, OrderInfo
from app.orchestrator.state import PendingAction
from app.orchestrator.texts import (
    cap_note,
    confirmation_question,
    money,
    not_found,
    order_cancelled,
    order_status_answer,
    policy_reason,
    refund_created,
    service_down,
)

ORDER = OrderInfo(
    order_id="ORD-1001",
    customer_id="cust_anya",
    status="delivered",
    items=[{"sku": "SNK", "title": "Кроссовки", "qty": 1, "price": 7990.0}],
    total_amount=7990.0,
    paid_amount=7990.0,
    created_at=datetime(2026, 5, 23, tzinfo=UTC),
    delivered_at=datetime(2026, 5, 27, tzinfo=UTC),
)


@pytest.mark.parametrize(
    ("amount", "text"),
    [(7990.0, "7 990 ₽"), (83990.5, "83 990,50 ₽"), (0.0, "0 ₽"), (1500.25, "1 500,25 ₽")],
)
def test_money(amount: float, text: str) -> None:
    assert money(amount) == text


def test_order_status_answer() -> None:
    assert order_status_answer(ORDER) == (
        "Заказ ORD-1001 доставлен.\n"
        "Дата доставки: 27.05.2026.\n"
        "Состав: Кроссовки — 1 шт.\n"
        "Оплачено: 7 990 ₽."
    )


def test_an_order_in_delivery_has_no_delivery_date() -> None:
    shipped = ORDER.model_copy(update={"status": "shipped", "delivered_at": None})

    assert "Дата доставки" not in order_status_answer(shipped)
    assert "передан в доставку и в пути" in order_status_answer(shipped)


def test_a_confirmation_repeats_the_action_and_its_note() -> None:
    pending = PendingAction(
        action="create_refund",
        order_id="ORD-1001",
        reason="Брак",
        amount=1000.0,
        currency="RUB",
        fingerprint=fingerprint("create_refund", "ORD-1001", amount=1000.0, reason="Брак"),
        idempotency_key="k",
        summary="Возврат 1 000 ₽ за заказ ORD-1001. Причина: Брак.",
        note="Сервис ограничил сумму.",
    )

    assert confirmation_question(pending) == (
        "Подтвердите: возврат 1 000 ₽ за заказ ORD-1001. Причина: Брак.\nСервис ограничил сумму."
    )


def test_results_of_actions() -> None:
    refund = ActionResult(
        action="create_refund",
        order_id="ORD-1001",
        status="created",
        performed_at=datetime(2026, 6, 1, tzinfo=UTC),
        amount=1000.0,
        reference="ref-1",
    )

    assert refund_created(refund) == (
        "Возврат 1 000 ₽ по заказу ORD-1001 создан. Номер возврата: ref-1. "
        "Срок зачисления денег — по политике возврата."
    )
    assert order_cancelled(refund).startswith("Заказ ORD-1001 отменён.")


@pytest.mark.parametrize(
    ("code", "policy_ref", "expected"),
    [
        (
            "ORDER_NOT_DELIVERED",
            "refund_policy:window_days=14",
            "возврат возможен только после доставки заказа.",
        ),
        (
            "RETURN_WINDOW_CLOSED",
            "refund_policy:window_days=14",
            "срок возврата истёк — вернуть товар можно в течение 14 дней после получения.",
        ),
        ("RETURN_WINDOW_CLOSED", "unknown-policy", "срок возврата истёк."),
        ("ALREADY_REFUNDED", "refund_policy:window_days=14", "по этому заказу возврат уже сделан."),
        (
            "SOMETHING_NEW",
            "refund_policy:window_days=14",
            "возврат по этому заказу сейчас недоступен.",
        ),
    ],
)
def test_policy_reasons(code: str, policy_ref: str, expected: str) -> None:
    eligibility = EligibilityInfo(
        order_id="ORD-1001",
        eligible=False,
        code=code,
        max_amount=0.0,
        currency="RUB",
        policy_ref=policy_ref,
    )

    text = policy_reason(eligibility)

    assert text == "Вернуть товар за заказ ORD-1001 сейчас нельзя: " + expected
    # The rule as the service names it is for the trace, not for the customer.
    assert "refund_policy:" not in text


def test_cap_note_and_service_down() -> None:
    eligibility = EligibilityInfo(
        order_id="ORD-1001",
        eligible=True,
        code="OK",
        max_amount=1000.0,
        currency="RUB",
        policy_ref="refund_policy:window_days=14",
    )
    error = ToolError("SERVICE_UNAVAILABLE", tool="orders.get_order", transient=True)

    assert cap_note(eligibility) == ("Сервис ограничил сумму: вернуть можно не более 1 000 ₽.")
    assert service_down(error) == (
        "Сервис временно недоступен. Повторить попытку, передать обращение оператору "
        "или закрыть запрос?"
    )
    assert not_found("ORD-9999") == (
        "Заказ ORD-9999 не найден. Проверьте номер: он выглядит так — ORD-1234."
    )
