"""Правила тени: что считается различием, на чём может работать повтор, что он сохраняет."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import httpx2
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.config import Settings
from app.integrations.errors import ToolError
from app.integrations.tools import OrderInfo, SupportTools
from app.llm.fake import FakeLlm
from app.orchestrator.checkpoint import checkpoint_serializer
from app.orchestrator.events import Event
from app.orchestrator.reads import note_read, record_reads
from app.orchestrator.runner import Diverged, Orchestrator, StaleScenario
from app.orchestrator.runtime import Runtime
from app.orchestrator.state import Read, Release, TurnDone, TurnFigures
from app.prompts import PromptRegistry
from app.rag.embeddings import FakeEmbedder
from app.rollout.shadow import Replay, ShadowTools, SilentStore, Spend, compare
from app.state.db import Database
from app.state.repositories import Store

START = datetime(2026, 12, 11, 12, tzinfo=UTC)
CONVERSATION = UUID("6f1d2c3e-0000-4000-8000-000000000001")


def figures(**fields: Any) -> TurnFigures:
    """Ход с ответом из базы знаний, если поле не говорит иного."""
    return TurnFigures.model_validate(
        {"outcome": "answered", "intent": "faq", "latency_ms": 1000, "cost_usd": 0.002, **fields}
    )


def a_turn(number: int = 1, *, kind: str = "new", scenario: str = "scenario-1") -> TurnDone:
    """Живой ход в том виде, как его хранит очередь."""
    return TurnDone.model_validate(
        {
            "input": {
                "kind": kind,
                "session": {
                    "conversation_id": str(CONVERSATION),
                    "scenario_id": scenario,
                    "user_id": "cust_anya",
                },
                "turn": {
                    "number": number,
                    "text": "Здравствуйте",
                    "redacted_text": "Здравствуйте",
                    "at": START.isoformat(),
                },
            },
            "release": {"variant": "stable"},
            "figures": {"outcome": "answered", "intent": "faq"},
        }
    )


# --- Что различается ---


def test_turns_that_came_to_the_same_thing_do_not_differ() -> None:
    assert compare(figures(), figures()) == {}


def test_another_intent_is_a_difference() -> None:
    difference = compare(figures(), figures(intent="refund"))

    assert difference == {"intent": {"live": "faq", "shadow": "refund"}}


def test_another_outcome_is_a_difference() -> None:
    difference = compare(figures(), figures(outcome="escalated", escalation_reason="TOOL_FAILURE"))

    assert difference == {
        "outcome": {
            "live": {"outcome": "answered"},
            "shadow": {"outcome": "escalated", "escalation_reason": "TOOL_FAILURE"},
        }
    }


def test_what_a_turn_waits_for_is_part_of_what_it_came_to() -> None:
    """Оба спрашивают клиента о чём-то; просьба номера заказа
    и просьба подтвердить действие — не один и тот же ход."""
    waiting = figures(outcome="awaiting_input", waiting="slot")
    confirming = figures(outcome="awaiting_input", waiting="confirmation")

    assert compare(waiting, confirming) == {
        "outcome": {
            "live": {"outcome": "awaiting_input", "waiting": "slot"},
            "shadow": {"outcome": "awaiting_input", "waiting": "confirmation"},
        }
    }
    assert compare(waiting, figures(outcome="awaiting_input", waiting="slot")) == {}


def test_two_escalations_differ_when_their_reasons_do() -> None:
    live = figures(outcome="escalated", escalation_reason="USER_REQUESTED")
    shadow = figures(outcome="escalated", escalation_reason="UNGROUNDED_ANSWER")

    # Ход без эскалации не даёт повода для сравнения.
    assert compare(live, live) == {}
    assert set(compare(live, shadow)) == {"outcome"}


@pytest.mark.parametrize(
    ("live_cost", "shadow_cost", "differs"),
    [
        (0.002, 0.003, False),  # в полтора раза: не больше того
        (0.002, 0.0031, True),
        (0.002, 0.001, False),  # дешевле — не проблема
        (0.0, 0.0, False),
        (0.0, 0.0004, True),  # вызов, где живой ход не делал ни одного
    ],
)
def test_a_replay_that_costs_more_than_half_again_the_live_turn_differs(
    live_cost: float, shadow_cost: float, differs: bool
) -> None:
    difference = compare(figures(cost_usd=live_cost), figures(cost_usd=shadow_cost))

    if not differs:
        assert difference == {}
        return
    entry = difference["cost"]
    assert (entry["live"], entry["shadow"]) == (live_cost, shadow_cost)
    # При нуле отношения нет; можно назвать только две суммы.
    assert entry["times"] == (None if live_cost == 0 else round(shadow_cost / live_cost, 2))


@pytest.mark.parametrize(
    ("live_ms", "shadow_ms", "differs"),
    [
        (1000, 1900, False),  # медленнее чем вдвое, но всё ещё меньше двух секунд
        (1000, 2500, True),
        (5000, 9000, False),  # менее чем вдвое медленнее
        (5000, 10000, False),  # ровно вдвое — это не больше чем вдвое
        (5000, 11000, True),
        (3000, 1000, False),  # быстрее — не проблема
    ],
)
def test_a_replay_that_took_more_than_twice_as_long_differs_when_it_was_slow(
    live_ms: float, shadow_ms: float, differs: bool
) -> None:
    difference = compare(figures(latency_ms=live_ms), figures(latency_ms=shadow_ms))

    assert ("latency" in difference) is differs
    if differs:
        assert difference["latency"]["times"] == round(shadow_ms / live_ms, 2)


def test_every_dimension_that_differs_is_there_and_nothing_else() -> None:
    difference = compare(
        figures(),
        figures(
            intent="refund",
            outcome="awaiting_input",
            waiting="confirmation",
            cost_usd=0.006,
            latency_ms=9000,
        ),
    )

    assert list(difference) == ["intent", "outcome", "cost", "latency"]
    assert (difference["cost"]["times"], difference["latency"]["times"]) == (3.0, 9.0)


# --- На чём может работать повтор ---


def build(*, dry_run: bool, store: Store, llm: FakeLlm) -> tuple[Orchestrator, SupportTools]:
    tools = SupportTools("http://localhost:8001", "http://localhost:8002", dry_run=dry_run)
    runtime = Runtime(
        settings=Settings(_env_file=None, environment="test"),
        llm=llm,
        tools=tools,
        embedder=FakeEmbedder(),
        db=Database.connect("postgresql+psycopg://u:p@localhost:5432/unused"),
        store=store,
        prompts=PromptRegistry(),
    )
    checkpointer = InMemorySaver(serde=checkpoint_serializer())
    return Orchestrator(runtime, checkpointer, namespace="shadow:"), tools


def stored() -> Store:
    return Store(Database.connect("postgresql+psycopg://u:p@localhost:5432/unused"))


def silent() -> SilentStore:
    return SilentStore(Database.connect("postgresql+psycopg://u:p@localhost:5432/unused"))


@pytest.mark.parametrize(
    ("dry_run", "store"), [(False, stored()), (True, stored()), (False, silent())]
)
async def test_a_replay_refuses_to_run_on_tools_that_act_or_a_store_that_keeps(
    dry_run: bool, store: Store
) -> None:
    orchestrator, tools = build(dry_run=dry_run, store=store, llm=FakeLlm())
    try:
        with pytest.raises(RuntimeError, match="dry run and a store that keeps nothing"):
            _ = [event async for event in orchestrator.replay(a_turn(), release=Release())]
    finally:
        await tools.close()


# --- Что выходит из повтора ---


class Stage:
    """Заменяет оркестратор повторов: возбуждает то, что задано сценарием, или выдаёт события."""

    def __init__(self) -> None:
        self.rt = SimpleNamespace(store=silent())
        self.raises: BaseException | None = None
        self.events: Sequence[Event] = (Event("done", {"outcome": "answered", "intent": "faq"}),)
        self.dropped: list[str] = []

    def thread(self, conversation_id: UUID, scenario_id: str) -> str:
        return f"shadow:{conversation_id}:{scenario_id}"

    async def replay(self, done: TurnDone, *, release: Release) -> AsyncIterator[Event]:
        if self.raises is not None:
            raise self.raises
        for event in self.events:
            yield event

    async def drop(self, thread: str) -> None:
        self.dropped.append(thread)


def replay_over(stage: Stage, clock: list[datetime]) -> Replay:
    tools = ShadowTools("http://localhost:8001", "http://localhost:8002")
    return Replay(cast(Orchestrator, stage), tools, now=lambda: clock[0])


async def test_a_replay_that_ran_says_what_the_turn_came_to() -> None:
    stage = Stage()
    stage.events = (
        Event("question", {"kind": "human_approval"}),
        Event("done", {"outcome": "awaiting_input", "waiting": "operator"}),
    )

    turn = await replay_over(stage, [START]).run(a_turn(), release=Release(variant="candidate"))

    assert (turn.result, turn.variant, turn.reason) == ("compared", "candidate", None)
    assert (turn.figures.outcome, turn.figures.waiting) == ("awaiting_input", "operator")


@pytest.mark.parametrize(
    "apart",
    [Diverged("the scenario is closed here"), StaleScenario("scenario s: another graph version")],
)
async def test_a_turn_that_cannot_be_run_on_the_same_dialogue_is_skipped_not_blamed_on_the_release(
    apart: Exception,
) -> None:
    stage = Stage()
    stage.raises = apart

    turn = await replay_over(stage, [START]).run(a_turn(), release=Release(variant="candidate"))

    assert turn.result == "skipped"
    assert turn.reason == str(apart)
    assert turn.figures is None


async def test_a_replay_that_failed_says_how() -> None:
    stage = Stage()
    stage.raises = RuntimeError("connection refused")

    turn = await replay_over(stage, [START]).run(a_turn(), release=Release(variant="candidate"))

    assert turn.result == "failed"
    assert turn.reason == "RuntimeError: connection refused"


async def test_a_replay_that_ended_without_a_result_failed() -> None:
    stage = Stage()
    stage.events = (Event("step", {"name": "intake", "phase": "end"}),)

    turn = await replay_over(stage, [START]).run(a_turn(), release=Release())

    assert (turn.result, turn.reason) == ("failed", "the turn ended without a result")


async def test_dialogues_nobody_answers_are_forgotten_and_the_rest_are_kept() -> None:
    stage = Stage()
    clock = [START]
    replay = replay_over(stage, clock)
    await replay.run(a_turn(1), release=Release())
    clock[0] = START + timedelta(hours=1)
    await replay.run(a_turn(1, scenario="scenario-2"), release=Release())
    clock[0] = START + timedelta(hours=3)

    # Первый запускался в последний раз три часа назад, второй —
    # два часа. С запасом в час первый забывается, второй остаётся.
    assert await replay.forget(idle_for=timedelta(hours=2, minutes=1)) == 1

    assert stage.dropped == [stage.thread(CONVERSATION, "scenario-1")]
    assert await replay.forget(idle_for=timedelta(minutes=30)) == 1
    assert stage.dropped == [
        stage.thread(CONVERSATION, "scenario-1"),
        stage.thread(CONVERSATION, "scenario-2"),
    ]


async def test_the_approvals_a_replay_asked_for_are_forgotten_once_they_expired() -> None:
    store = silent()
    asked = await store.create_approval(
        CONVERSATION,
        scenario_id="scenario-1",
        thread_id="thread",
        action={"action": "create_refund"},
        expires_at=START + timedelta(hours=1),
    )

    store.forget(START)

    assert await store.approval(asked.id) == asked
    store.forget(START + timedelta(hours=2))
    assert await store.approval(asked.id) is None


# --- Что стоят повторные прогоны ---


def test_what_the_replays_cost_is_counted_over_the_last_hour_only() -> None:
    spend = Spend()
    spend.add(1.5, at=START)
    spend.add(0.5, at=START + timedelta(minutes=30))
    spend.add(0.0, at=START + timedelta(minutes=40))  # ход, который ничего не стоил, не сохраняется

    assert spend.since(START) == 2.0
    assert spend.since(START + timedelta(minutes=15)) == 0.5
    assert spend.since(START + timedelta(hours=2)) == 0.0


# --- Что сервисы отвечают повтору ---


class Moved:
    """Сервисы такими, каковы они теперь: ничего из тех ответов, что получил живой ход."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.asked.append(f"{request.method} {request.url.path}")
        return httpx2.Response(503, json={"code": "DOWN", "message": "moved on"})


ORDER = {
    "id": "ORD-1001",
    "customer_id": "cust_anya",
    "status": "delivered",
    "items": [{"sku": "SHOE-42", "title": "Кроссовки", "qty": 1, "price": 7990.0}],
    "total_amount": 7990.0,
    "paid_amount": 7990.0,
    "created_at": "2026-11-20T10:00:00+00:00",
    "delivered_at": "2026-12-06T10:00:00+00:00",
}
#: Что живой ход сохраняет из него: каждое поле в том виде, в каком оно есть в JSON.
KEPT = OrderInfo.model_validate(ORDER).model_dump(mode="json")


async def test_a_read_is_answered_from_what_the_live_turn_was_answered() -> None:
    services = Moved()
    tools = ShadowTools("http://localhost:8001", "http://localhost:8002", transport=services)
    asked = {"order_id": "ORD-1001", "customer_id": "cust_anya"}
    tools.answer_from([Read(tool="get_order", args=asked, value=KEPT)])

    order = await tools.get_order("ORD-1001", customer_id="cust_anya")

    assert order == OrderInfo.model_validate(ORDER)
    assert services.asked == []


async def test_a_read_the_live_turn_did_not_make_goes_to_the_services() -> None:
    services = Moved()
    tools = ShadowTools("http://localhost:8001", "http://localhost:8002", transport=services)
    tools.answer_from(
        [
            Read(
                tool="get_order",
                args={"order_id": "ORD-1001", "customer_id": "cust_anya"},
                value=KEPT,
            )
        ]
    )

    # Другой заказ и тот же заказ для другого клиента: ни по одному прежде не отвечали.
    for order_id, customer in (("ORD-1002", "cust_anya"), ("ORD-1001", "cust_boris")):
        with pytest.raises(ToolError, match="SERVICE_UNAVAILABLE"):
            await tools.get_order(order_id, customer_id=customer)

    # Про каждый спрашивали столько раз, сколько позволяют повторы: сервис недоступен.
    assert sorted(set(services.asked)) == ["GET /orders/ORD-1001", "GET /orders/ORD-1002"]
    assert len(services.asked) > 2


async def test_a_read_that_failed_live_fails_the_same_way_in_the_replay() -> None:
    services = Moved()
    tools = ShadowTools("http://localhost:8001", "http://localhost:8002", transport=services)
    tools.answer_from(
        [
            Read(
                tool="get_order",
                args={"order_id": "ORD-9999", "customer_id": "cust_anya"},
                error={
                    "code": "ORDER_NOT_FOUND",
                    "tool": "get_order",
                    "detail": "HTTP 404",
                    "transient": False,
                },
            )
        ]
    )

    with pytest.raises(ToolError) as refused:
        await tools.get_order("ORD-9999", customer_id="cust_anya")

    assert (refused.value.code, refused.value.failed) == ("ORDER_NOT_FOUND", False)
    assert services.asked == []


def test_the_tools_of_a_replay_never_act_however_they_are_built() -> None:
    tools = ShadowTools("http://localhost:8001", "http://localhost:8002", transport=Moved())

    assert tools.dry_run is True
    with pytest.raises(TypeError):
        ShadowTools("http://localhost:8001", "http://localhost:8002", dry_run=False)


def test_only_the_reads_are_kept_and_only_while_a_turn_is_recorded() -> None:
    order = OrderInfo.model_validate(ORDER)
    refused = ToolError("ORDER_NOT_FOUND", tool="get_order", detail="HTTP 404")

    note_read("get_order", {"order_id": "ORD-1001"}, order)  # никто не записывает
    with record_reads() as reads:
        note_read("get_order", {"order_id": "ORD-1001"}, order)
        note_read("get_order", {"order_id": "ORD-9999"}, error=refused)
        note_read("check_eligibility", {"order_id": "ORD-1001"})
        note_read("create_refund", {"order_id": "ORD-1001"}, {"status": "created"})

    assert [(read.tool, read.args, read.value, read.error) for read in reads] == [
        ("get_order", {"order_id": "ORD-1001"}, KEPT, None),
        (
            "get_order",
            {"order_id": "ORD-9999"},
            None,
            {
                "code": "ORDER_NOT_FOUND",
                "tool": "get_order",
                "detail": "HTTP 404",
                "transient": False,
            },
        ),
        ("check_eligibility", {"order_id": "ORD-1001"}, None, None),
    ]
    # Сохранено так, как хранит очередь, и прочитано обратно тем же способом.
    kept = [Read.model_validate(read.model_dump(mode="json")) for read in reads]
    assert kept == reads
