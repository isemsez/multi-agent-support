"""Checkpoints in Postgres: a paused dialogue outlives the process; an older one does not resume."""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager

import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import text

from app.orchestrator import runner as runner_module
from app.orchestrator import texts
from app.orchestrator.checkpoint import checkpoint_serializer
from app.orchestrator.runner import Orchestrator
from app.orchestrator.state import PendingAction, Slots
from tests.integration.orchestrator.conftest import (
    Harness,
    ask_refund,
    done_of,
    message_of,
    question_of,
    routes,
)

pytestmark = pytest.mark.integration


async def clear_checkpoints(harness: Harness) -> None:
    async with harness.db.session() as session:
        await session.execute(text("TRUNCATE checkpoints, checkpoint_blobs, checkpoint_writes"))
        await session.commit()


async def checkpoints_left(harness: Harness) -> int:
    async with harness.db.session() as session:
        return int(await session.scalar(text("SELECT count(*) FROM checkpoints")))


def saver_from(dsn: str) -> AbstractAsyncContextManager[AsyncPostgresSaver]:
    """What the application holds: the saver with the serializer that knows the state models."""
    return AsyncPostgresSaver.from_conn_string(dsn, serde=checkpoint_serializer())


async def test_a_paused_dialogue_survives_a_restart(harness: Harness, test_db_url: str) -> None:
    dsn = test_db_url.replace("+psycopg", "", 1)
    await clear_checkpoints(harness)

    async with saver_from(dsn) as saver:
        await saver.setup()
        harness.restart(saver)
        await ask_refund(harness, "Вернуть товар из заказа ORD-1001, не подошёл размер")

    assert question_of(harness.turns[-1])["kind"] == "confirmation"  # type: ignore[index]
    assert await checkpoints_left(harness) > 0

    # Another process: nothing is left of the first one but the database.
    async with saver_from(dsn) as saver:
        harness.restart(saver)
        question = await harness.orchestrator.pending_question(await harness.saved())
        assert question is not None and question.kind == "confirmation"
        assert question.action is not None and question.action["order_id"] == "ORD-1001"
        conversation = await harness.saved()
        scenario_id = conversation.current_scenario_id
        assert scenario_id is not None
        thread_id = Orchestrator.thread_id(str(conversation.id), scenario_id)
        config = {"configurable": {"thread_id": thread_id}}
        # The state comes back as the models the nodes wrote, not as plain dictionaries.
        snapshot = await harness.orchestrator.graph.aget_state(config)
        assert isinstance(snapshot.values["pending_action"], PendingAction)
        assert isinstance(snapshot.values["slots"], Slots)

        events = await harness.send("Да")

    assert "Возврат 7 990 ₽ по заказу ORD-1001 создан" in message_of(events)
    assert await harness.refund_allowed() is False
    # A closed scenario takes its checkpoints with it.
    assert await checkpoints_left(harness) == 0


async def test_a_scenario_waiting_for_a_slot_survives_a_restart(
    harness: Harness, test_db_url: str
) -> None:
    dsn = test_db_url.replace("+psycopg", "", 1)
    await clear_checkpoints(harness)
    routes(harness.llm, "order_status", "other")

    async with saver_from(dsn) as saver:
        await saver.setup()
        harness.restart(saver)
        await harness.send("Где мой заказ?")

    async with saver_from(dsn) as saver:
        harness.restart(saver)
        events = await harness.send("1001")

    assert "Заказ ORD-1001 доставлен" in message_of(events)
    assert (await harness.saved()).current_scenario_id is None


async def test_a_scenario_paused_by_another_graph_version_cannot_be_resumed(
    refund_waiting_for_confirmation: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = refund_waiting_for_confirmation
    # The service was redeployed while the customer was thinking; the graph is another one now.
    monkeypatch.setattr(runner_module, "GRAPH_VERSION", runner_module.GRAPH_VERSION + 1)

    events = await harness.send("Да")

    assert message_of(events) == texts.START_OVER
    assert done_of(events) == {"outcome": "declined", "scenario_closed": True}
    assert await harness.refund_allowed() is True
    after = await harness.saved()
    assert after.current_scenario_id is None
    assert await harness.orchestrator.pending_question(after) is None
    assert [(role, content) for role, content, _ in await harness.history()][-2:] == [
        ("user", "Да"),
        ("assistant", texts.START_OVER),
    ]
    assert (await harness.outcomes())[-1] == (3, "declined")
