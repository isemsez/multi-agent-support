"""Стирает то, что хранилось достаточно долго. `make cleanup`
    показывает, что будет удалено; `--apply` стирает.

    uv run python scripts/cleanup.py               # what would go, and how much of it
    uv run python scripts/cleanup.py --apply       # erase it
    uv run python scripts/cleanup.py --days 400    # another age, to see what another rule would do

Что стирается и когда:

  - диалог, в который 30 дней никто не писал, теряет свои сообщения, чекпоинты, прогоны тени и
    элементы очереди, одобрения и статистику ходов. Речь о диалоге, переданном оператору и не
    взятом обратно, или о просто брошенном. Уходит и сам диалог, если на него не указывает что-то,
    что никогда не стирается: на него указывает тикет, и тикет хранит свою расшифровку переписки;
  - одобрение, ещё ждущее решения, сначала отзывается — действие не выполнится, — а
    то, что стёрто у диалога, пишется в журнал аудита, который никогда не стирается;
  - сырая статистика ходов — через 90 дней.

Никогда не стираются: `audit_log`, `tickets`, `rollout_events`, `flags` и база знаний.

`ON DELETE CASCADE` нигде нет: таблицы стираются по одной, из выписанного здесь списка,
    в одной транзакции — уходит либо всё, либо ничего. Dry-run делает ту же работу и
    откатывает её, так что он измеряет ровно то, что стёр бы `--apply`, и ничего больше.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID

from sqlalchemy import delete, exists, insert, select, text, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncConnection

from app.bootstrap import CHECKPOINT_TABLES
from app.config import Settings
from app.observability.logging import configure_logging
from app.runtime import run_async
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

#: Диалог, в который столько дней никто не писал, закрыт, что бы ни говорил его статус.
CLOSED_AFTER_DAYS = 30
#: Сырая статистика ходов хранится столько; дашборды хранят то, что уже нарисовали.
RAW_STATS_DAYS = 90
ERASED = "dialogue_erased"
BY = "cleanup"
REVOKED = "The dialogue was erased as old: the action will not run."

#: Потоки диалога называются `<conversation id>:<scenario id>`. Таблицы
#: чекпоинтов принадлежат LangGraph и не входят в модели: они стираются по потоку.
THREADS = tuple(
    text(f"DELETE FROM {table} WHERE thread_id LIKE :pattern") for table in CHECKPOINT_TABLES
)


@dataclass
class Taken:
    """Что было стёрто у одного диалога."""

    messages: int = 0
    checkpoints: int = 0
    shadow_runs: int = 0
    shadow_queue: int = 0
    approvals: int = 0
    approvals_revoked: int = 0
    turn_stats: int = 0

    def __add__(self, other: Taken) -> Taken:
        """Диалог за диалогом: что стёрто у обоих."""
        both = {f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)}
        return Taken(**both)

    @property
    def any(self) -> bool:
        return any(asdict(self).values())


@dataclass
class Erased:
    """Что стёр один прогон — или стёр бы."""

    dialogues: int = 0
    #: Из них диалоги, оставшиеся пустыми строками: на них указывает тикет.
    kept_for_tickets: int = 0
    content: Taken = field(default_factory=Taken)
    #: Статистика ходов старше своего срока, где бы она ни лежала.
    old_turn_stats: int = 0

    def lines(self) -> list[str]:
        """По строке на каждый вид; ни одной для видов, которых не было."""
        kept = f", {self.kept_for_tickets} kept for their tickets" if self.kept_for_tickets else ""
        rows = [(f"dialogues{kept}", self.dialogues)]
        rows += [(said, getattr(self.content, name)) for name, said in SAID.items()]
        rows.append(("turn statistics past their age", self.old_turn_stats))
        return [f"{name:<44} {count}" for name, count in rows if count]


#: Как называются вещи, взятые у диалогов, — поле `Taken` за полем.
SAID = {
    "messages": "messages",
    "checkpoints": "checkpoints",
    "shadow_runs": "shadow runs",
    "shadow_queue": "shadow queue items",
    "approvals": "approvals",
    "approvals_revoked": "approvals revoked while still pending",
    "turn_stats": "turn statistics of those dialogues",
}


async def run(
    db: Database,
    *,
    now: datetime,
    days: int = CLOSED_AFTER_DAYS,
    stats_days: int = RAW_STATS_DAYS,
    apply: bool = False,
) -> Erased:
    """Стереть то, что достаточно старо к моменту `now`; откатить, если `apply` не задан."""
    async with db.engine.connect() as connection:
        erased = await sweep(
            connection,
            before=now - timedelta(days=days),
            stats_before=now - timedelta(days=stats_days),
            now=now,
        )
        if apply:
            await connection.commit()
        else:
            await connection.rollback()
    return erased


async def sweep(
    connection: AsyncConnection, *, before: datetime, stats_before: datetime, now: datetime
) -> Erased:
    """Стереть каждый диалог, закрытый до `before`, затем старую статистику — всё или ничего.

    Диалоги заблокированы на время транзакции: ход, пришедший для одного
    из них в этот момент, подождёт — и обнаружит, что диалога больше нет.
    """
    erased = Erased()
    closed = (
        select(Conversation.id, exists().where(Ticket.conversation_id == Conversation.id))
        .where(Conversation.last_active_at < before)
        .order_by(Conversation.id)
        .with_for_update()
    )
    for conversation_id, has_ticket in (await connection.execute(closed)).all():
        taken = await _erase(connection, conversation_id, now=now)
        if not taken.any:
            # Уже стёрт более ранним прогоном и оставлен ради тикета: второй раз о нём не говорят.
            continue
        await connection.execute(
            insert(AuditLog).values(
                conversation_id=conversation_id,
                event_type=ERASED,
                payload={**asdict(taken), "kept_for_ticket": has_ticket},
            )
        )
        erased.dialogues += 1
        erased.kept_for_tickets += int(has_ticket)
        erased.content = erased.content + taken
        if not has_ticket:
            await connection.execute(delete(Conversation).where(Conversation.id == conversation_id))
    old = await _go(connection, delete(TurnStat).where(TurnStat.created_at < stats_before))
    erased.old_turn_stats = old
    return erased


async def _erase(connection: AsyncConnection, conversation_id: UUID, *, now: datetime) -> Taken:
    """Стереть содержимое одного диалога в том порядке, в каком позволяют его внешние ключи."""
    taken = Taken()
    # Сначала то, что ещё могло бы что-то сделать: действие, ждущее оператора, снимается.
    taken.approvals_revoked = await _go(
        connection,
        update(Approval)
        .where(Approval.conversation_id == conversation_id, Approval.status == "pending")
        .values(status="revoked", decided_at=now, decided_by=BY, note=REVOKED),
    )
    # Прогон тени указывает на свой элемент очереди, и оба — на диалог.
    taken.shadow_runs = await _go(
        connection, delete(ShadowRun).where(ShadowRun.conversation_id == conversation_id)
    )
    taken.shadow_queue = await _go(
        connection,
        delete(ShadowQueueItem).where(ShadowQueueItem.conversation_id == conversation_id),
    )
    for statement in THREADS:
        taken.checkpoints += await _go(connection, statement, {"pattern": f"{conversation_id}:%"})
    taken.messages = await _go(
        connection, delete(Message).where(Message.conversation_id == conversation_id)
    )
    taken.turn_stats = await _go(
        connection, delete(TurnStat).where(TurnStat.conversation_id == conversation_id)
    )
    taken.approvals = await _go(
        connection, delete(Approval).where(Approval.conversation_id == conversation_id)
    )
    return taken


async def _go(
    connection: AsyncConnection, statement: Any, parameters: dict[str, Any] | None = None
) -> int:
    """Выполнить один стирающий запрос; сказать, сколько строк он взял."""
    return cast(CursorResult[Any], await connection.execute(statement, parameters)).rowcount


def report(erased: Erased, *, now: datetime, apply: bool) -> str:
    """Что прогон сделал — или сделал бы, — в стольких строках, сколько нужно."""
    head = f"As of {now:%Y-%m-%d %H:%M} UTC."
    if not erased.lines():
        return "\n".join([head, "Nothing to erase."])
    said = "Erased:" if apply else "Would erase:"
    tail = "" if apply else "\n\nDry run: nothing is erased. Run again with --apply to erase."
    return "\n".join([head, said, *erased.lines()]) + tail


async def clean(args: argparse.Namespace) -> tuple[datetime, Erased]:
    """Соединиться, стереть то, что достаточно старо, как
    указывают аргументы, и закрыть соединение с базой данных."""
    settings = Settings()
    db = Database.connect(settings.database_url, pool_size=1)
    try:
        now = datetime.now(UTC)
        return now, await run(
            db, now=now, days=args.days, stats_days=args.stats_days, apply=args.apply
        )
    finally:
        await db.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Erase what has been kept long enough")
    parser.add_argument(
        "--apply", action="store_true", help="erase it; without this, only say what would go"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=CLOSED_AFTER_DAYS,
        help="a dialogue nobody has written to for this long is erased",
    )
    parser.add_argument(
        "--stats-days",
        type=int,
        default=RAW_STATS_DAYS,
        help="raw turn statistics are kept this long",
    )
    args = parser.parse_args(argv)
    if args.days < 1 or args.stats_days < 1:
        parser.error("--days and --stats-days count days, and start at one")
    configure_logging("ERROR")
    now, erased = run_async(clean(args))
    print(report(erased, now=now, apply=args.apply))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
