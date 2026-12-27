"""Тень: живые ходы, повторенные за кулисами на другом варианте, и что из этого вышло."""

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
    """Модель отвечает из базы знаний, и судья признаёт ответ обоснованным."""
    llm.decides("router", {"intent": "faq", "confidence": 0.95})
    llm.says("answer", ANSWER)
    llm.decides("groundedness", {"verdict": "supported", "unsupported": []})


def refund(rig: ShadowRig, harness: Harness) -> None:
    """Обе стороны читают один запрос одинаково: полный возврат по ORD-1001."""
    for llm in (harness.llm, rig.llm):
        routes(llm, "refund", "other")
        llm.decides("slot", {"reason": REFUND_REASON}, when=saying(REQUEST))


def acted(requests: list[str]) -> list[str]:
    """Запросы, которые изменили бы что-то в сервисах."""
    return [
        request for request in requests if request.endswith("/cancel") or request == "POST /refunds"
    ]


def total(registry: CollectorRegistry, name: str) -> float:
    """Счётчик по всем его сериям — так Prometheus читает страницу."""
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
    # Что вошло в граф: сообщение, диалог до него и то, на чём он работал.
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

    # Диалог, который уже работает на варианте тени, не трогают.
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
    # Персональные данные в очередь не попадают: повтор спрашивает о том, что хранится.
    assert opened.input.turn.text == (
        f"Вернуть товар из заказа ORD-1001, {REFUND_REASON}. Телефон [PHONE]"
    )
    assert opened.input.kind == "new"
    # Ход-ответ несёт то, что услышал остановленный узел, с тем же текстом.
    assert answered.input.kind == "answer"
    assert answered.input.reply == {"decision": None, "text": "Да"}


async def test_the_candidate_would_have_waited_for_an_operator_where_the_live_variant_acted(
    shadow: ShadowRig, harness: Harness
) -> None:
    refund(shadow, harness)
    await shadow.enable()

    first = await harness.send(REQUEST)
    assert question_of(first)["kind"] == "confirmation"  # type: ignore[index]

    # Первый ход привёл к одному и тому же на обеих сторонах.
    assert await shadow.drain() == 1
    (opened,) = await shadow.runs()
    assert opened["candidate"]["result"] == "compared"
    assert opened["candidate"]["figures"]["waiting"] == "confirmation"
    assert opened["diff"] == {}

    second = await harness.send("Да")
    assert message_of(second).startswith("Возврат")
    assert await harness.refund_allowed() is False  # живое действие выполнено, один раз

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

    # Ничто из повтора не дошло до живого диалога, его оператора и его записей.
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
    # Сервисам не задают те же вопросы второй раз: на каждое чтение отвечает запись
    # того, что сервис ответил живому ходу. И повтор для сервиса — тоже не ход.
    assert shadow.requests == []
    assert total(registry, "support_turns_total") == 0
    assert total(registry, "support_tool_calls_total") == 0


async def test_a_replay_is_answered_as_the_live_turn_was_though_the_services_moved_on(
    shadow: ShadowRig, harness: Harness
) -> None:
    """Клиент отвечает быстрее, чем воркер повторяет. К моменту, когда повторяется ход
    с просьбой подтвердить, живой возврат уже существует, и заказ больше не подходит."""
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
    # Первые два хода привели к одному и тому же на обеих сторонах — есть возврат или нет.
    assert (opened["diff"], asked["diff"]) == ({}, {})
    assert asked["candidate"]["figures"]["waiting"] == "confirmation"
    # Единственная разница — та, ради которой кандидат и заведён.
    assert confirmed["candidate"]["figures"]["waiting"] == "operator"
    assert set(confirmed["diff"]) == {"outcome"}


async def test_an_action_in_a_replay_executes_nothing(shadow: ShadowRig, harness: Harness) -> None:
    """Наоборот: живой диалог требует оператора, а стабильный вариант не потребовал бы."""
    refund(shadow, harness)
    # Живой диалог на кандидате, а тот требует оператора, прежде чем действовать.
    harness.release = Release(variant="candidate", human_approval_required=True)
    await shadow.enable(variant="stable")

    await harness.send(REQUEST)
    await harness.send("Да")
    assert await harness.refund_allowed() is True  # оператор ещё не решил

    assert await shadow.drain() == 2

    _, newest = await shadow.runs()
    assert newest["live"]["figures"]["waiting"] == "operator"
    assert newest["candidate"]["variant"] == "stable"
    assert newest["candidate"]["figures"]["outcome"] == "action_created"
    assert set(newest["diff"]) == {"outcome"}
    # Повтор сообщил, что возврат создан. Сервис о нём и не слышал.
    assert await harness.refund_allowed() is True
    assert acted(shadow.requests) == []


async def test_after_a_first_difference_the_turns_that_follow_are_not_compared(
    shadow: ShadowRig, harness: Harness
) -> None:
    await shadow.enable()
    # Живой диалог просит номер заказа; кандидат принимает сообщение за вопрос.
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

    # Сценарий кандидата закончился на первом ходе: сравнивать больше не с чем.
    _, newest = await shadow.runs()
    assert newest["candidate"] == {
        "result": "skipped",
        "variant": "candidate",
        "reason": "the scenario is closed here",
    }
    assert newest["diff"] == {}
    # Живой диалог продолжался, как будто ничего не случилось.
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
    # Один воркер упал с двумя ходами в работе. Следующий возвращает их и повторяет все три.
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

        # Через час трата уже вне окна бюджета, и ход повторяется.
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
    replay = shadow.worker.replay  # сторона воркера, в пространстве имён тени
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
    # Повтор записал свой чекпоинт с тем же идентификатором сценария; у живого диалога его нет.
    pointing = Conversation(id=harness.conversation.id, user_id=ANYA, current_scenario_id="abc123")
    with pytest.raises(StaleScenario):
        await live.open_scenario(pointing)
    assert [row["turn"] for row in await harness.stats()] == []


async def test_the_database_of_a_replay_refuses_a_write_nobody_planned_for(
    shadow: ShadowRig, harness: Harness
) -> None:
    with pytest.raises(DBAPIError, match="read-only"):
        await Store(shadow.reading).audit("unplanned")

    # Запись, которую повтор собирается сделать, ничего не сохраняет и ничего не пишет в аудит.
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

    # Своё имя сервиса в трейсах.
    assert settings.service_name == "support-bot-shadow"
