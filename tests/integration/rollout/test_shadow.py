"""The shadow: live turns replayed on another variant behind the scenes, and what came of it."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from prometheus_client import CollectorRegistry, generate_latest
from sqlalchemy.exc import DBAPIError

from app.config import Settings
from app.llm.fake import FakeLlm
from app.orchestrator.checkpoint import checkpoint_serializer
from app.orchestrator.runner import Orchestrator, StaleScenario
from app.orchestrator.state import Release, TurnDone
from app.rollout.worker import create_app, open_worker
from app.state.models import Conversation
from app.state.repositories import Store
from tests.helpers import ANYA, asgi_client
from tests.integration.orchestrator.conftest import (
    REFUND_REASON,
    Harness,
    advance,
    done_of,
    message_of,
    question_of,
    routes,
    saying,
)
from tests.integration.rollout.conftest import ShadowRig

pytestmark = pytest.mark.integration

QUESTION = "Как оплатить заказ?"
ANSWER = "Заказ можно оплатить картой, через СБП или частями на четыре платежа [1]."
REQUEST = f"Вернуть товар из заказа ORD-1001, {REFUND_REASON}"


def knows(llm: FakeLlm) -> None:
    """The model answers from the knowledge base, and the judge finds it supported."""
    llm.decides("router", {"intent": "faq", "confidence": 0.95})
    llm.says("answer", ANSWER)
    llm.decides("groundedness", {"verdict": "supported", "unsupported": []})


def refund(rig: ShadowRig, harness: Harness) -> None:
    """Both sides read one request the same way: a full refund of ORD-1001."""
    for llm in (harness.llm, rig.llm):
        routes(llm, "refund", "other")
        llm.decides("slot", {"reason": REFUND_REASON}, when=saying(REQUEST))


def acted(requests: list[str]) -> list[str]:
    """The requests that would have changed something in the services."""
    return [
        request for request in requests if request.endswith("/cancel") or request == "POST /refunds"
    ]


def total(registry: CollectorRegistry, name: str) -> float:
    """A counter over all of its series, as Prometheus reads the page."""
    page = generate_latest(registry).decode()
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in page.splitlines()
        if line.startswith(f"{name}{{") or line.startswith(f"{name} ")
    )


async def test_a_turn_is_queued_when_the_shadow_is_on_and_only_for_another_variant(
    shadow: ShadowRig, harness: Harness
) -> None:
    knows(harness.llm)
    await harness.send(QUESTION)

    assert await shadow.backlog() == {}

    await shadow.enable()
    await harness.send(QUESTION)

    assert await shadow.backlog() == {"queued": 1}
    item = await Store(harness.db).claim_shadow()
    assert item is not None and item.turn_no == 2
    done = TurnDone.model_validate(item.input)
    # What went into the graph: the message, the dialogue before it, and what it ran on.
    assert done.input.kind == "new"
    assert (done.input.turn.text, done.input.turn.number) == (QUESTION, 2)
    assert [(item.role, item.content) for item in done.input.history] == [
        ("user", QUESTION),
        ("assistant", ANSWER),
    ]
    assert done.release.variant == "stable"
    assert (done.figures.outcome, done.figures.intent, done.figures.waiting) == (
        "answered",
        "faq",
        None,
    )

    # A dialogue that already runs the variant the shadow would run is left alone.
    other = await harness.store.create_conversation(user_id=ANYA, variant="candidate")
    release = await shadow.releases.of_name("candidate")
    async for _ in harness.orchestrator.run(other, QUESTION, release=release):
        pass

    assert (await shadow.backlog()).get("queued") is None


async def test_the_queue_keeps_the_redacted_text_and_what_an_answer_said(
    shadow: ShadowRig, harness: Harness
) -> None:
    for llm in (harness.llm, shadow.llm):
        routes(llm, "refund", "other")
        llm.decides("slot", {"reason": REFUND_REASON}, when=lambda prompt: "ORD-1001" in prompt)
    await shadow.enable()

    first = await harness.send(
        f"Вернуть товар из заказа ORD-1001, {REFUND_REASON}. Телефон +7 900 123-45-67"
    )
    await harness.send("Да")

    assert question_of(first)["kind"] == "confirmation"  # type: ignore[index]
    store = Store(harness.db)
    opened = TurnDone.model_validate((await store.claim_shadow()).input)  # type: ignore[union-attr]
    answered = TurnDone.model_validate((await store.claim_shadow()).input)  # type: ignore[union-attr]
    # Personal data stayed out of the queue: a replay asks about what is stored.
    assert opened.input.turn.text == (
        f"Вернуть товар из заказа ORD-1001, {REFUND_REASON}. Телефон [PHONE]"
    )
    assert opened.input.kind == "new"
    # A turn that answers a question carries what the paused node heard, with the same text.
    assert answered.input.kind == "answer"
    assert answered.input.reply == {"decision": None, "text": "Да"}


async def test_the_candidate_would_have_waited_for_an_operator_where_the_live_variant_acted(
    shadow: ShadowRig, harness: Harness
) -> None:
    refund(shadow, harness)
    await shadow.enable()

    first = await harness.send(REQUEST)
    assert question_of(first)["kind"] == "confirmation"  # type: ignore[index]

    # The first turn came to the same thing on both sides.
    assert await shadow.drain() == 1
    (opened,) = await shadow.runs()
    assert opened["candidate"]["result"] == "compared"
    assert opened["candidate"]["figures"]["waiting"] == "confirmation"
    assert opened["diff"] == {}

    second = await harness.send("Да")
    assert message_of(second).startswith("Возврат")
    assert await harness.refund_allowed() is False  # the live action was executed, once

    assert await shadow.drain() == 1
    _, newest = await shadow.runs()
    assert newest["live"]["variant"] == "stable"
    assert newest["live"]["figures"]["outcome"] == "action_created"
    assert newest["candidate"]["figures"]["outcome"] == "awaiting_input"
    assert newest["candidate"]["figures"]["waiting"] == "operator"
    assert newest["diff"] == {
        "outcome": {
            "live": {"outcome": "action_created"},
            "shadow": {"outcome": "awaiting_input", "waiting": "operator"},
        }
    }

    # Nothing of the replay reached the live dialogue, its operator or its records.
    assert [row["turn"] for row in await harness.stats()] == [1, 2]
    assert await harness.store.pending_approvals() == []
    assert await harness.store.tickets() == []
    assert "approval_requested" not in await harness.trail()
    saved = await harness.saved()
    assert (saved.status, saved.turn_count, saved.current_scenario_id) == ("active", 2, None)
    assert acted(shadow.requests) == []
    registry = shadow.worker.metrics.registry
    assert (
        registry.get_sample_value(
            "support_shadow_runs_total", {"result": "compared", "differs": "no"}
        )
        == 1
    )
    assert (
        registry.get_sample_value(
            "support_shadow_runs_total", {"result": "compared", "differs": "yes"}
        )
        == 1
    )
    assert registry.get_sample_value("support_shadow_diff_total", {"dimension": "outcome"}) == 1
    # The services were not asked the same questions again: each read was answered from what it
    # answered the live turn. No replay is a turn of the service either.
    assert shadow.requests == []
    assert total(registry, "support_turns_total") == 0
    assert total(registry, "support_tool_calls_total") == 0


async def test_a_replay_is_answered_as_the_live_turn_was_though_the_services_moved_on(
    shadow: ShadowRig, harness: Harness
) -> None:
    """The customer answers faster than the worker replays. By the time the turn that asked
    for confirmation is replayed, the live refund exists, and the order is no longer eligible."""
    for llm in (harness.llm, shadow.llm):
        routes(llm, "refund", "other")
        llm.decides("slot", {"reason": None}, when=saying("Хочу вернуть товар из заказа ORD-1001"))
        llm.decides("slot", {"order_id": "ORD-1001", "reason": REFUND_REASON})
    await shadow.enable()

    first = await harness.send("Хочу вернуть товар из заказа ORD-1001")
    second = await harness.send(REFUND_REASON.capitalize())
    await harness.send("Да")

    assert done_of(first)["waiting"] == "slot"
    assert question_of(second)["kind"] == "confirmation"  # type: ignore[index]
    assert await harness.refund_allowed() is False

    assert await shadow.drain() == 3

    opened, asked, confirmed = await shadow.runs()
    # The two first turns came to the same thing on both sides, the refund existing or not.
    assert (opened["diff"], asked["diff"]) == ({}, {})
    assert asked["candidate"]["figures"]["waiting"] == "confirmation"
    # The only difference is the one the candidate is there to make.
    assert confirmed["candidate"]["figures"]["waiting"] == "operator"
    assert set(confirmed["diff"]) == {"outcome"}


async def test_an_action_in_a_replay_executes_nothing(shadow: ShadowRig, harness: Harness) -> None:
    """The other way round: the live dialogue demands an operator, the stable one would not."""
    refund(shadow, harness)
    # A live dialogue on the candidate, which demands an operator before it acts.
    harness.release = Release(variant="candidate", human_approval_required=True)
    await shadow.enable(variant="stable")

    await harness.send(REQUEST)
    await harness.send("Да")
    assert await harness.refund_allowed() is True  # the operator has not decided yet

    assert await shadow.drain() == 2

    _, newest = await shadow.runs()
    assert newest["live"]["figures"]["waiting"] == "operator"
    assert newest["candidate"]["variant"] == "stable"
    assert newest["candidate"]["figures"]["outcome"] == "action_created"
    assert set(newest["diff"]) == {"outcome"}
    # The replay said the refund was created. The service never heard of it.
    assert await harness.refund_allowed() is True
    assert acted(shadow.requests) == []


async def test_after_a_first_difference_the_turns_that_follow_are_not_compared(
    shadow: ShadowRig, harness: Harness
) -> None:
    await shadow.enable()
    # The live dialogue asks for the order number; the candidate takes the message for a question.
    routes(harness.llm, "refund", "other")
    harness.llm.decides("slot", {"reason": REFUND_REASON}, when=saying("Хочу вернуть товар"))
    harness.llm.decides("slot", {"order_id": "ORD-1001", "reason": REFUND_REASON})
    knows(shadow.llm)

    first = await harness.send("Хочу вернуть товар")

    assert done_of(first)["waiting"] == "slot"
    assert await shadow.drain() == 1
    (opened,) = await shadow.runs()
    assert opened["live"]["figures"]["waiting"] == "slot"
    assert {"intent", "outcome"} <= set(opened["diff"])

    await harness.send("ORD-1001")
    assert await shadow.drain() == 1

    # The candidate's scenario ended on the first turn: there is no dialogue left to compare.
    _, newest = await shadow.runs()
    assert newest["candidate"] == {
        "result": "skipped",
        "variant": "candidate",
        "reason": "the scenario is closed here",
    }
    assert newest["diff"] == {}
    # The live dialogue went on as if nothing had happened.
    saved = await harness.saved()
    assert saved.status == "active"
    assert (await harness.stats())[-1]["outcome"] == "awaiting_input"


async def test_two_takers_never_take_the_same_turn_and_what_was_left_running_is_put_back(
    shadow: ShadowRig, harness: Harness
) -> None:
    knows(harness.llm)
    knows(shadow.llm)
    await shadow.enable()
    for _ in range(3):
        await harness.send(QUESTION)
    store = Store(harness.db)

    taken = await asyncio.gather(store.claim_shadow(), store.claim_shadow())

    assert len({item.id for item in taken}) == 2
    assert await shadow.backlog() == {"queued": 1, "running": 2}
    # A worker went down with two turns in hand. The next one puts them back and replays all three.
    assert await shadow.drain() == 3
    assert await shadow.backlog() == {}
    assert [run["turn_no"] for run in await shadow.runs()] == [1, 2, 3]


async def test_over_its_budget_for_the_hour_the_worker_waits_and_the_queue_can_be_seen(
    shadow: ShadowRig, harness: Harness
) -> None:
    knows(harness.llm)
    knows(shadow.llm)
    await shadow.enable()
    shadow.worker.spend.add(6.0, at=harness.clock[0])
    await harness.send(QUESTION)
    stop = asyncio.Event()
    task = asyncio.create_task(shadow.worker.run(stop))
    try:
        await asyncio.sleep(0.2)
        assert await shadow.backlog() == {"queued": 1}
        registry = shadow.worker.metrics.registry
        assert registry.get_sample_value("support_shadow_queue_items", {"status": "queued"}) == 1.0

        # An hour later the spend is out of the window, and the turn is replayed.
        advance(harness, hours=2)
        for _ in range(200):
            if not await shadow.backlog():
                break
            await asyncio.sleep(0.02)
        assert await shadow.backlog() == {}
    finally:
        stop.set()
        assert await task == 1


async def test_a_replay_runs_in_threads_of_its_own_and_says_what_it_ran_on(
    shadow: ShadowRig, harness: Harness
) -> None:
    replay = shadow.worker.replay  # the worker's side, in the namespace of the shadow
    live = Orchestrator(harness.runtime, InMemorySaver(serde=checkpoint_serializer()))
    thread = live.thread(harness.conversation.id, "abc123")
    assert thread == f"{harness.conversation.id}:abc123"
    assert replay.orchestrator.thread(harness.conversation.id, "abc123") == f"shadow:{thread}"

    routes(shadow.llm, "other")
    done = TurnDone.model_validate(
        {
            "input": {
                "kind": "new",
                "session": {
                    "conversation_id": str(harness.conversation.id),
                    "scenario_id": "abc123",
                    "user_id": ANYA,
                },
                "turn": {"text": "Здравствуйте", "at": harness.clock[0].isoformat()},
            },
            "release": {"variant": "stable"},
            "figures": {"outcome": "answered"},
        }
    )
    events = [
        event
        async for event in replay.orchestrator.replay(done, release=Release(variant="candidate"))
    ]

    ended = events[-1]
    assert ended.type == "done"
    assert (ended.data["outcome"], ended.data["intent"], ended.data["variant"]) == (
        "clarified",
        "other",
        "candidate",
    )
    assert (ended.data["waiting"], ended.data["escalation_reason"]) == (None, None)
    # The replay wrote its checkpoint under the same scenario id; the live dialogue has none.
    pointing = Conversation(id=harness.conversation.id, user_id=ANYA, current_scenario_id="abc123")
    with pytest.raises(StaleScenario):
        await live.open_scenario(pointing)
    assert [row["turn"] for row in await harness.stats()] == []


async def test_the_database_of_a_replay_refuses_a_write_nobody_planned_for(
    shadow: ShadowRig, harness: Harness
) -> None:
    with pytest.raises(DBAPIError, match="read-only"):
        await Store(shadow.reading).audit("unplanned")

    # A write a replay plans for keeps nothing, and says nothing.
    await shadow.store.audit("approval_requested")
    assert await shadow.store.audit_trail(harness.conversation.id) == []


async def test_the_worker_answers_that_it_is_alive_and_what_it_has_counted(
    shadow: ShadowRig,
) -> None:
    async with asgi_client(create_app(shadow.worker)) as client:
        health = await client.get("/healthz")
        page = await client.get("/metrics")

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "service": "support-bot-shadow"}
    assert page.status_code == 200
    assert "support_shadow_runs_total" in page.text
    assert "support_shadow_diff_total" in page.text


async def test_the_worker_is_built_with_nothing_that_could_change_a_live_dialogue(
    test_db_url: str, logged: Any
) -> None:
    settings = Settings(_env_file=None, environment="test", database_url=test_db_url, redis_url="")
    async with open_worker(settings) as worker:
        runtime = worker.replay.orchestrator.rt

        assert runtime.tools.dry_run is True
        assert runtime.store.keeps_writes is False
        assert runtime.obs.live is False
        assert worker.budget_usd == settings.budget.max_shadow_cost_per_hour_usd
        with pytest.raises(DBAPIError, match="read-only"):
            await Store(runtime.db).audit("unplanned")

    # Its own service in the traces.
    assert settings.service_name == "support-bot-shadow"
