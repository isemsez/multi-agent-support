"""Action scenarios end to end: a cancellation, refunds the service refuses, the sum ceiling."""

from __future__ import annotations

import pytest

from app.llm.types import LlmUnavailableError
from app.orchestrator import texts
from tests.helpers import ANYA
from tests.integration.orchestrator.conftest import (
    Harness,
    ask_refund,
    done_of,
    message_of,
    question_of,
    routes,
    tools_of,
)

pytestmark = pytest.mark.integration


async def test_an_order_is_cancelled_after_confirmation(harness: Harness) -> None:
    routes(harness.llm, "cancel")

    events = await harness.send("Отмените заказ ORD-1003")

    question = question_of(events)
    assert question["text"] == "Подтвердите: отмена заказа ORD-1003."
    assert question["action"]["action"] == "cancel_order"
    assert done_of(events)["outcome"] == "awaiting_input"

    events = await harness.send("Да")

    assert message_of(events) == (
        "Заказ ORD-1003 отменён. Если оплата была списана, деньги вернутся по политике возврата."
    )
    assert done_of(events)["outcome"] == "action_created"
    assert tools_of(events) == ["cancel_order"]
    assert await harness.trail() == ["action_executed"]
    order = await harness.tools.get_order("ORD-1003", customer_id=ANYA)
    assert order.status == "cancelled"


async def test_an_order_that_left_the_warehouse_cannot_be_cancelled(harness: Harness) -> None:
    routes(harness.llm, "cancel")

    events = await harness.send("Отмените заказ ORD-1001")

    assert message_of(events) == (
        "Заказ ORD-1001 доставлен, отменить его уже нельзя. "
        "Отменить заказ можно, пока он в обработке."
    )
    assert done_of(events)["outcome"] == "answered"
    assert tools_of(events) == ["get_order"]
    assert question_of(events) is None
    assert done_of(events)["scenario_closed"] is True


@pytest.mark.parametrize(
    ("order_id", "expected"),
    [
        ("ORD-1003", "возврат возможен только после доставки заказа"),
        ("ORD-1002", "срок возврата истёк: вернуть товар можно в течение 14 дней после получения"),
        ("ORD-1004", "по этому заказу возврат уже сделан"),
    ],
)
async def test_a_refund_the_service_refuses_never_reaches_confirmation(
    harness: Harness, order_id: str, expected: str
) -> None:
    events = await ask_refund(harness, f"Вернуть товар из заказа {order_id}, не подошёл размер")

    # The refusal names the rule of the service, so the customer can see why.
    assert (
        f"Вернуть товар за заказ {order_id} сейчас нельзя: {expected}"
        " (refund_policy:window_days=14)." in message_of(events)
    )
    assert question_of(events) is None
    assert done_of(events)["outcome"] == "answered"
    assert tools_of(events) == ["get_order", "check_eligibility"]
    assert await harness.refund_allowed() is True


async def test_the_refund_sum_is_cut_to_the_ceiling_of_the_service(harness: Harness) -> None:
    events = await ask_refund(harness, "Верните 9000 ₽ за заказ ORD-1001")

    question = question_of(events)
    assert question is not None
    assert question["text"] == (
        "Подтвердите: возврат 7 990 ₽ за заказ ORD-1001. Причина: не подошёл размер.\n"
        "Сервис ограничил сумму: вернуть можно не более 7 990 ₽ (refund_policy:window_days=14)."
    )
    assert question["action"]["amount"] == 7990.0

    events = await harness.send("Да")

    assert "Возврат 7 990 ₽ по заказу ORD-1001 создан" in message_of(events)


async def test_a_partial_refund_keeps_the_sum_the_customer_named(harness: Harness) -> None:
    events = await ask_refund(harness, "Верните 5000 ₽ за заказ ORD-1001")

    question = question_of(events)
    assert question is not None
    assert question["text"] == (
        "Подтвердите: возврат 5 000 ₽ за заказ ORD-1001. Причина: не подошёл размер."
    )
    assert question["action"]["amount"] == 5000.0

    events = await harness.send("Да")

    assert "Возврат 5 000 ₽ по заказу ORD-1001 создан" in message_of(events)
    assert done_of(events)["outcome"] == "action_created"


async def test_a_confirmed_answer_sent_again_runs_nothing(
    refund_waiting_for_confirmation: Harness,
) -> None:
    harness = refund_waiting_for_confirmation
    await harness.send("Да, подтверждаю")

    again = await harness.send("Да, подтверждаю")

    # The scenario is closed: the repeated answer is a new request that nobody can read.
    assert message_of(again) == texts.CLARIFY
    assert tools_of(again) == []
    assert await harness.refund_allowed() is False
    assert (await harness.trail()).count("action_executed") == 1


async def test_without_a_model_the_customers_own_words_serve_as_the_reason(
    harness: Harness,
) -> None:
    harness.llm.fail("slot", LlmUnavailableError("down"), calls=5)
    routes(harness.llm, "refund", "other")

    first = await harness.send("Хочу вернуть товар из заказа ORD-1001")

    assert message_of(first) == texts.SLOT_QUESTIONS["reason"]

    second = await harness.send("Не подошёл размер")

    question = question_of(second)
    assert question is not None
    assert question["text"] == (
        "Подтвердите: возврат 7 990 ₽ за заказ ORD-1001. Причина: Не подошёл размер."
    )

    events = await harness.send("Да")

    assert "Возврат 7 990 ₽ по заказу ORD-1001 создан" in message_of(events)
