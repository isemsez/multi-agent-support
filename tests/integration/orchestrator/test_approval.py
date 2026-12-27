"""Вариант, требующий оператора: ничего необратимого не выполняется, пока человек не одобрит это."""

from __future__ import annotations

from uuid import UUID

import pytest

from app.orchestrator import texts
from app.state.models import Approval
from tests.integration.orchestrator.conftest import (
    Harness,
    advance,
    done_of,
    message_of,
    question_of,
    ticket_of,
    tools_of,
)

pytestmark = pytest.mark.integration


def approval_id_of(harness: Harness) -> str:
    """Одобрение, которого ждёт сценарий, — каким бы ходом его ни запросили."""
    for events in harness.turns:
        question = question_of(events)
        if question is not None and question["approval_id"]:
            return str(question["approval_id"])
    raise AssertionError("no approval was asked for")


async def approval_of(harness: Harness) -> Approval:
    approval = await harness.store.approval(UUID(approval_id_of(harness)))
    assert approval is not None
    return approval


async def test_the_operator_must_approve_before_the_action_runs(
    refund_awaiting_operator: Harness,
) -> None:
    harness = refund_awaiting_operator
    question = question_of(harness.turns[-1])
    assert question is not None
    assert question["text"] == texts.ASKING_OPERATOR
    assert [option["value"] for option in question["options"]] == ["decline"]
    waiting = await harness.store.pending_approvals()
    assert [str(row.id) for row in waiting] == [question["approval_id"]]
    assert waiting[0].action["amount"] == 7990.0
    assert await harness.refund_allowed() is True

    # Сообщение клиента тем временем передаётся дальше, а не читается как ответ.
    events = await harness.send("Очень жду")

    # Ход кончается тем же вопросом: его сформулировали под только что переданный комментарий.
    asked = question_of(events)
    assert asked is not None and asked["text"] == texts.COMMENT_PASSED
    assert (await harness.history())[-1] == ("assistant", texts.COMMENT_PASSED, "question")
    approval = await approval_of(harness)
    assert [item["text"] for item in approval.comments["items"]] == ["Очень жду"]
    again = await harness.orchestrator.pending_question(await harness.saved())
    assert again is not None and again.text == texts.COMMENT_PASSED

    events = await harness.decide(approval_id_of(harness), "approved", note="Проверила заказ")

    assert "Возврат 7 990 ₽ по заказу ORD-1001 создан" in message_of(events)
    assert done_of(events)["outcome"] == "action_created"
    assert tools_of(events) == ["create_refund"]
    approval = await approval_of(harness)
    assert (approval.status, approval.decided_by, approval.note) == (
        "approved",
        "operator_olga",
        "Проверила заказ",
    )
    assert await harness.trail() == ["approval_requested", "approval_decided", "action_executed"]
    assert (await harness.saved()).current_scenario_id is None


async def test_a_rejection_by_the_operator_cancels_the_action(
    refund_awaiting_operator: Harness,
) -> None:
    harness = refund_awaiting_operator
    before = await harness.history()

    events = await harness.decide(approval_id_of(harness), "rejected", note="Нужно фото брака")

    assert message_of(events) == "Оператор не одобрил действие, и оно отменено. Нужно фото брака"
    assert done_of(events)["outcome"] == "declined"
    assert await harness.refund_allowed() is True
    assert (await harness.saved()).current_scenario_id is None
    # Решение — ход оператора: сообщение клиента для него не выдумывается.
    assert (await harness.history())[:-1] == before
    assert (await harness.history())[-1][0] == "assistant"


async def test_the_customer_can_withdraw_while_the_operator_is_deciding(
    refund_awaiting_operator: Harness,
) -> None:
    harness = refund_awaiting_operator

    events = await harness.send("Отмена")

    assert message_of(events) == texts.DECLINED
    approval = await approval_of(harness)
    assert (approval.status, approval.note) == ("revoked", "withdrawn")
    assert await harness.store.pending_approvals() == []
    assert await harness.refund_allowed() is True


async def test_an_approval_that_timed_out_cancels_the_action(
    refund_awaiting_operator: Harness,
) -> None:
    harness = refund_awaiting_operator
    advance(harness, hours=25)

    events = await harness.send("Ну что там?")

    assert message_of(events) == texts.APPROVAL_EXPIRED
    approval = await approval_of(harness)
    assert approval.status == "expired"
    assert await harness.refund_allowed() is True
    assert (await harness.saved()).current_scenario_id is None


async def test_an_approval_given_after_the_deadline_runs_nothing(
    refund_awaiting_operator: Harness,
) -> None:
    harness = refund_awaiting_operator
    advance(harness, hours=25)

    events = await harness.decide(approval_id_of(harness), "approved")

    assert ticket_of(events)["reason"] == "GUARDRAIL"
    assert tools_of(events) == []
    assert await harness.refund_allowed() is True
    trail = await harness.store.audit_trail(harness.conversation.id)
    assert trail[-1].event_type == "action_refused"
    assert trail[-1].payload is not None and trail[-1].payload["refusal"] == "APPROVAL_EXPIRED"


async def test_asking_for_a_person_while_the_operator_decides_hands_everything_over(
    refund_awaiting_operator: Harness,
) -> None:
    harness = refund_awaiting_operator

    events = await harness.send("Позовите человека")

    assert ticket_of(events)["reason"] == "USER_REQUESTED"
    approval = await approval_of(harness)
    assert approval.status == "revoked"
    assert await harness.refund_allowed() is True


async def test_closing_the_scenario_withdraws_its_approval(
    refund_awaiting_operator: Harness,
) -> None:
    harness = refund_awaiting_operator

    assert await harness.orchestrator.reset(await harness.saved()) is True

    approval = await approval_of(harness)
    assert (approval.status, approval.note) == ("revoked", "scenario closed")
    assert await harness.store.pending_approvals() == []
