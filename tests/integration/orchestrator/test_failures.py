"""When a service fails: what the customer is told, who decides what happens, what is recorded."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from app.orchestrator import texts
from app.orchestrator.runner import Orchestrator
from app.orchestrator.state import PendingAction
from app.rag.embeddings import EmbeddingError, FakeEmbedder
from mocks.common import ChaosRule
from tests.helpers import ANYA
from tests.integration.orchestrator.conftest import (
    Harness,
    done_of,
    message_of,
    of_type,
    question_of,
    routes,
    steps_of,
    ticket_of,
    tools_of,
)

pytestmark = pytest.mark.integration

DOWN = (
    "Сервис временно недоступен. Повторить попытку, передать обращение оператору "
    "или закрыть запрос?"
)


class DownEmbedder:
    """The embedding service is away."""

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise EmbeddingError("embeddings are down")


def orders_down(harness: Harness) -> None:
    harness.orders_chaos.replace([ChaosRule(target="get_order", mode="error")])


async def test_a_read_that_fails_asks_the_customer_what_to_do(harness: Harness) -> None:
    routes(harness.llm, "order_status")
    orders_down(harness)

    events = await harness.send("Где заказ ORD-1001?")

    question = question_of(events)
    assert question is not None
    assert question["kind"] == "failure_choice"
    assert question["text"] == DOWN
    assert [option["value"] for option in question["options"]] == ["retry", "escalate", "stop"]
    assert of_type(events, "message") == []
    assert done_of(events)["outcome"] == "fallback"
    assert done_of(events)["scenario_closed"] is False
    assert (await harness.stats())[0]["tool_errors"] == 1

    harness.orders_chaos.clear()

    events = await harness.send("Повторить")

    assert "Заказ ORD-1001 доставлен" in message_of(events)
    assert done_of(events)["outcome"] == "answered"
    assert tools_of(events) == ["get_order"]
    assert (await harness.saved()).current_scenario_id is None


async def test_the_customer_can_close_a_failed_request(harness: Harness) -> None:
    routes(harness.llm, "order_status")
    orders_down(harness)
    await harness.send("Где заказ ORD-1001?")

    events = await harness.send("Нет, закройте запрос")

    assert message_of(events) == texts.STOPPED
    assert done_of(events)["outcome"] == "declined"
    assert done_of(events)["scenario_closed"] is True


async def test_the_ways_a_failure_offers_are_understood_as_they_were_offered(
    harness: Harness,
) -> None:
    """The question says «закрыть запрос» and «передать обращение оператору»: written just so,
    without the openings the rules knew, each is still read for what it is."""
    routes(harness.llm, "order_status")
    orders_down(harness)
    await harness.send("Где заказ ORD-1001?")

    events = await harness.send("Передать обращение оператору")

    assert ticket_of(events)["reason"] == "TOOL_FAILURE"
    assert done_of(events)["outcome"] == "escalated"

    # And a new dialogue, where the customer closes the request in the words of the question.
    conversation = await harness.store.create_conversation(user_id=ANYA)
    harness.conversation = conversation
    await harness.send("Где заказ ORD-1001?")
    events = await harness.send("Закрыть запрос")

    assert message_of(events) == texts.STOPPED
    assert done_of(events)["outcome"] == "declined"


async def test_asking_for_a_person_after_a_failure_hands_the_request_over(harness: Harness) -> None:
    routes(harness.llm, "order_status")
    orders_down(harness)
    await harness.send("Где заказ ORD-1001?")

    events = await harness.send("Дайте оператора")

    assert ticket_of(events)["reason"] == "TOOL_FAILURE"
    assert message_of(events) == texts.handed_over(ticket_of(events)["ticket_id"])
    assert await harness.outcomes() == [(1, "fallback"), (2, "escalated")]


async def test_after_two_retries_the_failed_read_is_handed_over(harness: Harness) -> None:
    routes(harness.llm, "order_status")
    orders_down(harness)
    await harness.send("Где заказ ORD-1001?")

    for _ in range(2):
        assert question_of(await harness.send("Повторить")) is not None
    events = await harness.send("Повторить")

    # The third request to repeat is not passed to the service: the limit has been reached.
    assert ticket_of(events)["reason"] == "TOOL_FAILURE"
    assert tools_of(events) == []
    assert await harness.outcomes() == [
        (1, "fallback"),
        (2, "fallback"),
        (3, "fallback"),
        (4, "escalated"),
    ]


async def test_a_search_that_fails_can_be_repeated(harness: Harness) -> None:
    routes(harness.llm, "faq")
    harness.llm.says("answer", "Картой, через СБП или частями [1].")
    harness.llm.decides("groundedness", {"verdict": "supported"})
    harness.runtime.embedder = DownEmbedder()

    events = await harness.send("Как оплатить заказ?")

    question = question_of(events)
    assert question is not None and question["kind"] == "failure_choice"
    assert done_of(events)["outcome"] == "fallback"
    assert steps_of(events)[-1] == "relevance"

    harness.runtime.embedder = FakeEmbedder()

    events = await harness.send("Повторить")

    assert message_of(events) == "Картой, через СБП или частями [1]."
    # The search is repeated; the request is not classified and routed a second time.
    assert "retrieval" in steps_of(events)
    assert "route" not in steps_of(events)


async def test_a_write_that_fails_twice_is_handed_over_with_an_unknown_outcome(
    refund_waiting_for_confirmation: Harness,
) -> None:
    harness = refund_waiting_for_confirmation
    harness.refunds_chaos.replace([ChaosRule(target="create_refund", mode="error")])

    events = await harness.send("Да, подтверждаю")

    ticket = ticket_of(events)
    assert ticket["reason"] == "OUTCOME_UNKNOWN"
    assert message_of(events) == (
        f"{texts.outcome_unknown()} Номер обращения: {ticket['ticket_id']}."
    )
    assert done_of(events)["outcome"] == "escalated"
    # The second call carries the same idempotency key: safe to repeat, honest about the doubt.
    assert tools_of(events) == ["create_refund", "create_refund"]
    assert await harness.trail() == ["action_outcome_unknown"]
    assert await harness.refund_allowed() is True


async def test_a_refund_refused_at_the_last_moment_is_explained(
    refund_waiting_for_confirmation: Harness,
) -> None:
    harness = refund_waiting_for_confirmation
    # Another channel refunds the order after the customer has seen the confirmation.
    await harness.tools.create_refund(
        "ORD-1001", customer_id=ANYA, amount=7990.0, reason="фото брака", idempotency_key="other-1"
    )

    events = await harness.send("Да")

    assert message_of(events) == "Действие с этим заказом уже выполнено."
    assert done_of(events)["outcome"] == "answered"
    assert done_of(events)["scenario_closed"] is True
    assert await harness.trail() == ["action_failed"]


async def test_a_crash_inside_the_graph_ends_the_turn_with_an_honest_message(
    harness: Harness,
) -> None:
    routes(harness.llm, "order_status")
    harness.llm.fail("router", RuntimeError("boom"))

    events = await harness.send("Где заказ ORD-1001?")

    assert of_type(events, "error")[0].data == {
        "code": "turn_failed",
        "message": texts.TURN_FAILED,
    }
    assert message_of(events) == texts.TURN_FAILED
    assert done_of(events)["outcome"] == "fallback"
    assert done_of(events)["scenario_closed"] is True
    assert (await harness.saved()).current_scenario_id is None
    assert (await harness.history())[-1] == ("assistant", texts.TURN_FAILED, "fallback")

    # The dialogue itself is not broken.
    events = await harness.send("Где заказ ORD-1001?")

    assert "Заказ ORD-1001 доставлен" in message_of(events)


async def test_consent_given_to_another_action_never_executes(
    refund_awaiting_operator: Harness,
) -> None:
    harness = refund_awaiting_operator
    question = question_of(harness.turns[-1])
    assert question is not None and question["approval_id"]
    conversation = await harness.saved()
    scenario_id = conversation.current_scenario_id
    assert scenario_id is not None
    config = {
        "configurable": {"thread_id": Orchestrator.thread_id(str(conversation.id), scenario_id)}
    }
    # The action changes behind the confirmation: the amount is no longer the one the customer saw.
    snapshot = await harness.orchestrator.graph.aget_state(config)
    shown = snapshot.values["pending_action"]
    assert isinstance(shown, PendingAction)
    tampered = shown.model_copy(update={"amount": 1.0})
    await harness.orchestrator.graph.aupdate_state(
        config, {"pending_action": tampered}, as_node="prepare_approval"
    )

    events = await harness.decide(question["approval_id"], "approved")

    # The operator said yes, the customer said yes, and still nothing ran: not to that action.
    assert ticket_of(events)["reason"] == "GUARDRAIL"
    assert tools_of(events) == []
    assert await harness.refund_allowed() is True
    trail = await harness.store.audit_trail(harness.conversation.id)
    assert [entry.event_type for entry in trail] == [
        "approval_requested",
        "approval_decided",
        "action_refused",
    ]
    assert trail[-1].payload == {
        "refusal": "FINGERPRINT_MISMATCH",
        "action": "create_refund",
        "order_id": "ORD-1001",
    }
