"""The conversation routes: creating a dialogue, talking to it, reading it, the limits."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from uuid import UUID, uuid4

import pytest

from app.orchestrator import texts
from app.state.repositories import TurnRecord
from mocks.common import ChaosRule
from tests.helpers import Sse, sse_events
from tests.integration.api.conftest import RATE, Api, advance, routes

pytestmark = pytest.mark.integration


def types_of(events: list[Sse]) -> list[str]:
    return [event.event for event in events]


async def create_costing(api: Api, conversation_id: UUID, amount: str) -> None:
    """A turn that cost `amount` dollars, as a live model would have left behind."""
    await api.harness.store.record_turn(
        TurnRecord(
            conversation_id=conversation_id,
            scenario_id="earlier",
            turn_no=1,
            variant="stable",
            outcome="answered",
            latency_ms=10,
            cost_usd=Decimal(amount),
            now=api.harness.clock[0],
        )
    )


async def test_a_conversation_is_created_and_reads_empty(api: Api) -> None:
    conversation_id = await api.create()

    state = await api.state(conversation_id)

    assert (state["status"], state["turn_count"], state["cost_usd"]) == ("active", 0, 0.0)
    assert (state["messages"], state["scenario"], state["ticket_id"]) == ([], None, None)
    assert state["user_id"] == "cust_anya"


async def test_a_message_is_answered_as_a_stream_of_events(api: Api) -> None:
    routes(api.harness.llm, "order_status")
    conversation_id = await api.create()

    events = await api.send(conversation_id, "Где заказ ORD-1001?")

    assert types_of(events)[0] == "step"
    assert types_of(events)[-1] == "done"
    assert "message" in types_of(events)
    message = sse_events(events, "message")[0]
    assert "Заказ ORD-1001 доставлен" in message["text"]
    assert message["kind"] == "answer"
    done = sse_events(events, "done")[0]
    assert (done["outcome"], done["scenario_closed"], done["llm_calls"]) == ("answered", True, 1)
    # The interface reads the cost in roubles: the ledger's dollars at the rate of the catalogue.
    assert done["cost_rub"] == done["cost_usd"] * RATE
    assert sse_events(events, "tool")[0]["name"] == "get_order"
    state = await api.state(conversation_id)
    assert [(row["role"], row["kind"]) for row in state["messages"]] == [
        ("user", None),
        ("assistant", "answer"),
    ]
    assert (state["turn_count"], state["scenario"]) == (1, None)
    # The dialogue is free again once the turn is over.
    assert api.context.lock.held == set()


async def test_a_question_arrives_with_its_buttons_and_the_answer_goes_on(api: Api) -> None:
    routes(api.harness.llm, "refund", "other")
    api.harness.llm.decides("slot", {"reason": "не подошёл размер"})
    conversation_id = await api.create()

    events = await api.send(conversation_id, "Вернуть товар из заказа ORD-1001, не подошёл размер")

    question = sse_events(events, "question")[-1]
    assert question["kind"] == "confirmation"
    assert [option["value"] for option in question["options"]] == ["confirm", "decline"]
    assert question["action"]["amount"] == 7990.0
    assert sse_events(events, "done")[0]["scenario_closed"] is False
    state = await api.state(conversation_id)
    assert state["scenario"]["status"] == "awaiting_confirmation"
    assert state["scenario"]["slots"]["order_id"] == "ORD-1001"
    assert state["scenario"]["question"]["kind"] == "confirmation"

    events = await api.send(conversation_id, "Да")

    assert "Возврат 7 990 ₽ по заказу ORD-1001 создан" in sse_events(events, "message")[0]["text"]
    assert (await api.state(conversation_id))["scenario"] is None


async def test_the_sources_of_an_answer_are_events_of_their_own(api: Api) -> None:
    routes(api.harness.llm, "faq")
    api.harness.llm.says("answer", "Картой, через СБП или частями [1].")
    api.harness.llm.decides("groundedness", {"verdict": "supported"})
    conversation_id = await api.create()

    events = await api.send(conversation_id, "Как оплатить заказ?")

    citation = sse_events(events, "citation")[0]
    assert (citation["index"], citation["doc_id"], citation["version"]) == (1, "faq", "1")
    assert types_of(events).index("citation") < types_of(events).index("message")
    stored = (await api.state(conversation_id))["messages"][-1]
    assert stored["citations"][0]["doc_id"] == "faq"


async def test_a_card_number_is_stopped_before_any_model_sees_it(api: Api) -> None:
    conversation_id = await api.create()

    events = await api.send(conversation_id, "Моя карта 4111 1111 1111 1111")

    assert sse_events(events, "message")[0]["text"] == texts.CARD_WARNING
    assert api.harness.llm.requests == []
    assert (await api.state(conversation_id))["messages"][0]["content"] == "Моя карта [CARD]"


@pytest.mark.parametrize("text", ["", "   ", "x" * 2001])
async def test_a_message_is_text_of_a_reasonable_length(api: Api, text: str) -> None:
    conversation_id = await api.create()

    response = await api.client.post(
        f"/api/conversations/{conversation_id}/messages", json={"text": text}
    )

    assert response.status_code == 422
    assert (await api.state(conversation_id))["turn_count"] == 0


async def test_an_unknown_conversation_is_a_plain_json_not_found(api: Api) -> None:
    response = await api.client.post(
        f"/api/conversations/{uuid4()}/messages", json={"text": "Привет"}
    )

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"] == {"code": "not_found", "message": "Диалог не найден."}


async def test_too_many_messages_in_a_minute_are_refused_with_a_sentence(api: Api) -> None:
    api.context.settings.limits.messages_per_minute_per_conversation = 2
    routes(api.harness.llm, "order_status")
    conversation_id = await api.create()
    await api.send(conversation_id, "Где заказ ORD-1001?")
    await api.send(conversation_id, "Где заказ ORD-1001?")

    response = await api.client.post(
        f"/api/conversations/{conversation_id}/messages", json={"text": "Ещё раз"}
    )

    assert response.status_code == 429
    assert response.json() == {
        "error": {"code": "too_many_messages", "message": texts.LIMIT_MESSAGES}
    }
    # The refusal costs nothing: the model was not asked.
    assert api.harness.llm.count("router") == 2


async def test_a_dialogue_has_a_number_of_turns_it_may_not_exceed(api: Api) -> None:
    api.context.settings.limits.max_turns_per_conversation = 1
    routes(api.harness.llm, "order_status")
    conversation_id = await api.create()
    await api.send(conversation_id, "Где заказ ORD-1001?")

    response = await api.client.post(
        f"/api/conversations/{conversation_id}/messages", json={"text": "Ещё раз"}
    )

    assert response.status_code == 429
    assert response.json()["error"] == {"code": "turn_limit", "message": texts.LIMIT_TURNS}


async def test_one_address_may_not_flood_the_service(api: Api) -> None:
    api.context.settings.limits.turns_per_minute_per_ip = 1
    routes(api.harness.llm, "order_status")
    first, second = await api.create(), await api.create()
    await api.send(first, "Где заказ ORD-1001?")

    response = await api.client.post(
        f"/api/conversations/{second}/messages", json={"text": "Где заказ ORD-1001?"}
    )

    assert response.status_code == 429
    assert response.json()["error"] == {"code": "too_many_requests", "message": texts.LIMIT_IP}


async def test_dialogues_are_not_created_without_end_from_one_address(api: Api) -> None:
    api.context.settings.limits.conversations_per_minute_per_ip = 2
    await api.create()
    await api.create()

    response = await api.client.post("/api/conversations", json={})

    assert response.status_code == 429
    assert response.json()["error"] == {
        "code": "too_many_conversations",
        "message": texts.LIMIT_IP,
    }


async def test_a_conversation_without_an_account_gets_a_random_name(api: Api) -> None:
    response = await api.client.post("/api/conversations", json={})

    assert response.status_code == 201
    user_id = (await api.state(UUID(response.json()["id"])))["user_id"]
    assert user_id.startswith("anon-") and len(user_id) > 20


async def test_a_dialogue_that_spent_its_budget_is_stopped(api: Api) -> None:
    routes(api.harness.llm, "order_status")
    conversation_id = await api.create()
    await create_costing(api, conversation_id, "0.60")

    response = await api.client.post(
        f"/api/conversations/{conversation_id}/messages", json={"text": "Где заказ ORD-1001?"}
    )

    assert response.status_code == 429
    assert response.json()["error"] == {"code": "budget_exhausted", "message": texts.LIMIT_COST}


async def test_an_exhausted_hourly_budget_pauses_every_dialogue(api: Api) -> None:
    api.context.settings.budget.max_cost_per_hour_usd = 5.0
    routes(api.harness.llm, "order_status")
    spender, other = await api.create(), await api.create()
    await create_costing(api, spender, "5.00")

    response = await api.client.post(
        f"/api/conversations/{other}/messages", json={"text": "Где заказ ORD-1001?"}
    )

    assert response.status_code == 429
    assert response.json()["error"] == {"code": "spend_paused", "message": texts.LIMIT_SPEND}


async def test_a_second_message_of_a_dialogue_waits_for_the_first(api: Api) -> None:
    routes(api.harness.llm, "order_status")
    api.harness.orders_chaos.replace(
        [ChaosRule(target="get_order", mode="latency", latency_ms=300)]
    )
    conversation_id = await api.create()
    url = f"/api/conversations/{conversation_id}/messages"

    first, second = await asyncio.gather(
        api.client.post(url, json={"text": "Где заказ ORD-1001?"}),
        api.client.post(url, json={"text": "Где заказ ORD-1001?"}),
    )

    assert sorted((first.status_code, second.status_code)) == [200, 409]
    refused = second if second.status_code == 409 else first
    assert refused.json()["error"] == {"code": "busy", "message": texts.BUSY}
    assert api.context.lock.held == set()
    assert await api.context.redis.get(f"lock:conv:{conversation_id}") is None


async def test_a_dialogue_handed_to_an_operator_gets_a_receipt_not_an_answer(api: Api) -> None:
    routes(api.harness.llm, "other")
    conversation_id = await api.create()
    events = await api.send(conversation_id, "Позовите оператора")
    ticket = sse_events(events, "escalation")[0]["ticket_id"]
    assert (await api.state(conversation_id))["status"] == "escalated"

    events = await api.send(conversation_id, "Вы уже посмотрели?")

    assert types_of(events) == ["message", "done"]
    assert sse_events(events, "message")[0] == {
        "text": texts.receipt(ticket),
        "kind": "receipt",
        "citations": [],
        "ticket_id": ticket,
    }
    # The graph did not run: no classification, no tool, no cost.
    assert api.harness.llm.count("router") == 1
    assert (await api.state(conversation_id))["ticket_id"] == ticket
    stored = (await api.state(conversation_id))["messages"][-2:]
    assert [(row["role"], row["kind"], row["ticket_id"]) for row in stored] == [
        ("user", None, None),
        ("assistant", "receipt", ticket),
    ]


async def test_reset_closes_the_open_scenario(api: Api) -> None:
    routes(api.harness.llm, "refund", "other")
    api.harness.llm.decides("slot", {"reason": "не подошёл размер"})
    conversation_id = await api.create()
    await api.send(conversation_id, "Вернуть товар из заказа ORD-1001, не подошёл размер")
    assert (await api.state(conversation_id))["scenario"] is not None

    response = await api.client.post(f"/api/conversations/{conversation_id}/reset")

    assert response.status_code == 200
    assert response.json() == {"reset": True}
    assert (await api.state(conversation_id))["scenario"] is None
    response = await api.client.post(f"/api/conversations/{conversation_id}/reset")
    assert response.json() == {"reset": False}
    response = await api.client.post(f"/api/conversations/{uuid4()}/reset")
    assert response.status_code == 404


async def test_after_a_week_of_silence_the_dialogue_starts_over(api: Api) -> None:
    routes(api.harness.llm, "order_status", "other")
    conversation_id = await api.create()
    await api.send(conversation_id, "Где мой заказ?")
    assert (await api.state(conversation_id))["scenario"]["status"] == "slot_filling"
    advance(api.harness, days=8)

    events = await api.send(conversation_id, "1001")

    # The old question is forgotten: a bare number is now a request nobody can read.
    assert sse_events(events, "message")[-1]["text"] == texts.CLARIFY
    assert (await api.state(conversation_id))["scenario"] is None


async def test_a_turn_goes_on_when_the_browser_disconnects(api: Api) -> None:
    routes(api.harness.llm, "order_status")
    api.harness.orders_chaos.replace(
        [ChaosRule(target="get_order", mode="latency", latency_ms=400)]
    )
    conversation_id = await api.create()

    async with api.client.stream(
        "POST",
        f"/api/conversations/{conversation_id}/messages",
        json={"text": "Где заказ ORD-1001?"},
    ) as response:
        assert response.status_code == 200
        async for _ in response.aiter_bytes():
            break  # the browser is gone after the first bytes

    for _ in range(100):
        state = await api.state(conversation_id)
        if state["turn_count"]:
            break
        await asyncio.sleep(0.05)
    assert state["messages"][-1]["content"].startswith("Заказ ORD-1001 доставлен")
    assert state["turn_count"] == 1
    assert api.context.lock.held == set()


async def test_the_pages_are_served_and_never_reused_without_a_check(api: Api) -> None:
    for path in ("/", "/admin"):
        response = await api.client.get(path)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert response.headers["cache-control"] == "no-cache"
    for name in ("app.js", "admin.js", "money.js", "style.css"):
        response = await api.client.get(f"/static/{name}")
        assert response.status_code == 200, name
        # Assets change with a deploy: the browser asks before it runs an old script again.
        assert response.headers["cache-control"] == "no-cache"
        again = await api.client.get(
            f"/static/{name}", headers={"If-None-Match": response.headers["etag"]}
        )
        assert again.status_code == 304
        assert again.headers["cache-control"] == "no-cache"
