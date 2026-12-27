"""Очистка стирает всё достаточно старое — либо целиком,
либо никак — и хранит то, что не стирается никогда."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

from app.bootstrap import CHECKPOINT_TABLES
from app.state.db import Database
from app.state.models import (
    Approval,
    AuditLog,
    Conversation,
    Message,
    ShadowQueueItem,
    ShadowRun,
    Ticket,
    TurnStat,
)
from app.state.repositories import Store
from scripts import cleanup
from scripts.cleanup import Erased, Taken

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
DAY = timedelta(days=1)


async def kept(
    db: Database, *, idle: timedelta, turns: int, status: str = "active"
) -> Conversation:
    """Диалог, который в последний раз был активен `idle`
    назад, с сообщениями и записями статистики по числу ходов."""
    async with db.session() as session:
        conversation = Conversation(
            user_id="cust_anya",
            variant="stable",
            status=status,
            turn_count=turns,
            last_active_at=NOW - idle,
        )
        session.add(conversation)
        await session.flush()
        for number in range(1, turns + 1):
            session.add(
                Message(
                    conversation_id=conversation.id,
                    turn_no=number,
                    role="user",
                    content=f"Ход {number}",
                )
            )
            session.add(
                TurnStat(
                    conversation_id=conversation.id,
                    turn_no=number,
                    variant="stable",
                    latency_ms=10,
                    created_at=NOW - idle,
                )
            )
        await session.commit()
    return conversation


async def approval(db: Database, conversation: Conversation, status: str) -> Approval:
    """Действие диалога: ждёт оператора или решено оператором."""
    async with db.session() as session:
        row = Approval(
            conversation_id=conversation.id,
            scenario_id="refund",
            thread_id=f"{conversation.id}:refund",
            action={"kind": "refund", "order_id": "ORD-1001"},
            status=status,
            expires_at=NOW + DAY,
            decided_at=None if status == "pending" else NOW,
            decided_by=None if status == "pending" else "operator",
        )
        session.add(row)
        await session.commit()
    return row


async def shadowed(db: Database, conversation: Conversation, *, turn: int) -> None:
    """Ход в очереди тени и то, что воркер из него сделал."""
    async with db.session() as session:
        item = ShadowQueueItem(
            conversation_id=conversation.id,
            scenario_id="refund",
            turn_no=turn,
            input={},
            status="done",
        )
        session.add(item)
        await session.flush()
        session.add(
            ShadowRun(
                queue_id=item.id,
                conversation_id=conversation.id,
                turn_no=turn,
                live={"variant": "stable"},
                candidate={"result": "compared", "variant": "candidate"},
                diff={},
            )
        )
        await session.commit()


async def ticket(db: Database, conversation: Conversation) -> Ticket:
    async with db.session() as session:
        row = Ticket(
            conversation_id=conversation.id,
            scenario_id="refund",
            reason="TOOL_FAILURE",
            summary={"text": "Сервис не отвечает"},
            transcript="USER: Хочу вернуть товар",
        )
        session.add(row)
        await session.commit()
    return row


async def checkpointed(db: Database, thread: str) -> None:
    """Что LangGraph хранит о потоке через собственный
    чекпоинтер: чекпоинт, его блобы и его записи."""
    async with AsyncPostgresSaver.from_conn_string(
        db.engine.url.render_as_string(hide_password=False).replace("+psycopg", "", 1)
    ) as saver:
        state = empty_checkpoint()
        config = {
            "configurable": {"thread_id": thread, "checkpoint_ns": "", "checkpoint_id": state["id"]}
        }
        await saver.aput(config, state, {"source": "test"}, {})
        await saver.aput_writes(
            config, [("messages", [{"role": "user", "content": "Привет"}])], "task-1"
        )


async def count(db: Database, model: type) -> int:
    async with db.session() as session:
        return int(await session.scalar(select(func.count()).select_from(model)) or 0)


async def threads(db: Database, prefix: str) -> int:
    """Сколько строк чекпоинтов приходится на потоки диалога."""
    rows = 0
    async with db.engine.connect() as connection:
        for table in CHECKPOINT_TABLES:
            found = await connection.scalar(
                text(f"SELECT count(*) FROM {table} WHERE thread_id LIKE :pattern"),
                {"pattern": f"{prefix}%"},
            )
            rows += int(found or 0)
    return rows


async def test_the_dry_run_measures_what_would_go_and_takes_nothing(db: Database) -> None:
    await kept(db, idle=31 * DAY, turns=3)
    await kept(db, idle=DAY, turns=2)

    erased = await cleanup.run(db, now=NOW, apply=False)

    assert (erased.dialogues, erased.content.messages, erased.content.turn_stats) == (1, 3, 3)
    assert await count(db, Conversation) == 2
    assert await count(db, Message) == 5
    assert await count(db, AuditLog) == 0


async def test_an_old_dialogue_goes_whole_its_pending_approval_revoked_and_the_erasing_audited(
    db: Database,
) -> None:
    old = await kept(db, idle=31 * DAY, turns=3)
    recent = await kept(db, idle=DAY, turns=1)
    await checkpointed(db, f"{old.id}:refund")
    await checkpointed(db, f"{old.id}:other-scenario")
    await checkpointed(db, f"{recent.id}:status")
    kept_rows = await threads(db, f"{old.id}:%")
    assert kept_rows > 2
    await approval(db, old, "pending")
    await approval(db, old, "approved")
    await shadowed(db, old, turn=1)

    erased = await cleanup.run(db, now=NOW, apply=True)

    assert erased == Erased(
        dialogues=1,
        content=Taken(
            messages=3,
            checkpoints=kept_rows,
            shadow_runs=1,
            shadow_queue=1,
            approvals=2,
            approvals_revoked=1,
            turn_stats=3,
        ),
    )
    assert await Store(db).conversation(old.id) is None
    assert await count(db, Conversation) == 1
    assert await count(db, Message) == 1
    assert (
        await count(db, Approval),
        await count(db, ShadowRun),
        await count(db, ShadowQueueItem),
    ) == (0, 0, 0)
    assert await threads(db, f"{old.id}:%") == 0
    assert await threads(db, f"{recent.id}:%") > 0

    (said,) = await Store(db).audit_trail(old.id)
    assert said.event_type == "dialogue_erased"
    assert said.payload == {
        **erased.content.__dict__,
        "kept_for_ticket": False,
    }


async def test_a_dialogue_a_ticket_points_at_stays_as_an_empty_row(db: Database) -> None:
    handed_over = await kept(db, idle=40 * DAY, turns=2, status="escalated")
    made = await ticket(db, handed_over)

    erased = await cleanup.run(db, now=NOW, apply=True)

    assert (erased.dialogues, erased.kept_for_tickets) == (1, 1)
    assert erased.content.messages == 2
    left = await Store(db).conversation(handed_over.id)
    assert left is not None and left.status == "escalated"
    assert (await count(db, Message), await count(db, TurnStat)) == (0, 0)
    assert await Store(db).ticket(made.id) is not None
    (said,) = await Store(db).audit_trail(handed_over.id)
    assert said.payload is not None and said.payload["kept_for_ticket"] is True


async def test_turn_statistics_past_their_age_go_wherever_they_are(db: Database) -> None:
    live = await kept(db, idle=DAY, turns=1)
    async with db.session() as session:
        session.add(
            TurnStat(
                conversation_id=live.id,
                turn_no=99,
                variant="stable",
                latency_ms=10,
                created_at=NOW - 100 * DAY,
            )
        )
        await session.commit()
    await kept(db, idle=200 * DAY, turns=1)

    erased = await cleanup.run(db, now=NOW, apply=True)

    # Старый диалог унёс с собой свою трёхмесячную статистику; ещё одна строка пережила свой срок.
    assert (erased.dialogues, erased.content.turn_stats, erased.old_turn_stats) == (1, 1, 1)
    left = await Store(db).conversation(live.id)
    assert left is not None and left.turn_count == 1


async def test_what_was_erased_is_not_spoken_of_twice(db: Database) -> None:
    handed_over = await kept(db, idle=40 * DAY, turns=1, status="escalated")
    await ticket(db, handed_over)
    await kept(db, idle=31 * DAY, turns=1)
    assert (await cleanup.run(db, now=NOW, apply=True)).dialogues == 2
    said = await count(db, AuditLog)

    assert await cleanup.run(db, now=NOW, apply=True) == Erased()
    assert await count(db, AuditLog) == said
    assert await count(db, Conversation) == 1


async def test_when_one_table_refuses_nothing_goes(db: Database) -> None:
    old = await kept(db, idle=31 * DAY, turns=2)
    await approval(db, old, "pending")
    # Таблица, которую добавили уже после того, как написали
    # очистку; она указывает на диалог без каскадного удаления.
    async with db.engine.begin() as connection:
        await connection.execute(
            text("CREATE TABLE added_later (conversation_id uuid REFERENCES conversations(id))")
        )
        await connection.execute(
            text("INSERT INTO added_later (conversation_id) VALUES (:id)"), {"id": old.id}
        )

    with pytest.raises(IntegrityError):
        await cleanup.run(db, now=NOW, apply=True)

    # Сообщения на месте, одобрение всё ещё ждёт, диалог на месте: и в аудите ничего не появилось.
    assert await Store(db).conversation(old.id) is not None
    assert await count(db, Message) == 2
    assert [row.status for row in await _approvals(db, old.id)] == ["pending"]
    assert await count(db, AuditLog) == 0
    async with db.engine.begin() as connection:
        await connection.execute(text("DROP TABLE added_later"))


async def _approvals(db: Database, conversation_id: UUID) -> list[Approval]:
    async with db.session() as session:
        return list(
            (
                await session.scalars(
                    select(Approval).where(Approval.conversation_id == conversation_id)
                )
            ).all()
        )
