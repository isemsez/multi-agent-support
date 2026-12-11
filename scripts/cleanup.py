"""Erases what has been kept long enough. `make cleanup` says what would go; `--apply` erases it.

    uv run python scripts/cleanup.py               # what would go, and how much of it
    uv run python scripts/cleanup.py --apply       # erase it
    uv run python scripts/cleanup.py --days 400    # another age, to see what another rule would do

What goes, and when (architecture, section 15):

  - a dialogue nobody has written to for 30 days — handed over and never taken back, or simply
    left — loses its messages, checkpoints, shadow runs and queue items, approvals and turn
    statistics. The dialogue itself goes too, unless something that is never erased points at
    it: a ticket does, and the ticket keeps the transcript of its own;
  - an approval still pending is revoked first — the action will not run — and what was erased
    of a dialogue is written to the audit log, which is never erased;
  - raw turn statistics after 90 days.

Never erased: `audit_log`, `tickets`, `rollout_events`, `flags` and the knowledge base.

There is no `ON DELETE CASCADE` anywhere: the tables are erased one by one, from a list written
out here, in one transaction — either all of it goes or none of it does. The dry run does the
same work and rolls it back, so that it measures what `--apply` would erase and nothing else.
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

#: A dialogue nobody has written to for this long is closed, whatever its status says.
CLOSED_AFTER_DAYS = 30
#: Raw turn statistics are kept this long; the dashboards keep what they have drawn already.
RAW_STATS_DAYS = 90
ERASED = "dialogue_erased"
BY = "cleanup"
REVOKED = "The dialogue was erased as old: the action will not run."

#: The threads of a dialogue are named `<conversation id>:<scenario id>`. The checkpoint tables
#: belong to LangGraph and are not among the models: they are erased by the thread.
THREADS = tuple(
    text(f"DELETE FROM {table} WHERE thread_id LIKE :pattern") for table in CHECKPOINT_TABLES
)


@dataclass
class Taken:
    """What was erased of one dialogue."""

    messages: int = 0
    checkpoints: int = 0
    shadow_runs: int = 0
    shadow_queue: int = 0
    approvals: int = 0
    approvals_revoked: int = 0
    turn_stats: int = 0

    def __add__(self, other: Taken) -> Taken:
        """Dialogue by dialogue: what was erased of both."""
        both = {f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)}
        return Taken(**both)

    @property
    def any(self) -> bool:
        return any(asdict(self).values())


@dataclass
class Erased:
    """What one run erased, or would have."""

    dialogues: int = 0
    #: Of those, the dialogues that stayed as empty rows: a ticket points at them.
    kept_for_tickets: int = 0
    content: Taken = field(default_factory=Taken)
    #: Turn statistics past their own age, wherever they are.
    old_turn_stats: int = 0

    def lines(self) -> list[str]:
        """A line per kind of thing; none for the kinds that were not there."""
        kept = f", {self.kept_for_tickets} kept for their tickets" if self.kept_for_tickets else ""
        rows = [(f"dialogues{kept}", self.dialogues)]
        rows += [(said, getattr(self.content, name)) for name, said in SAID.items()]
        rows.append(("turn statistics past their age", self.old_turn_stats))
        return [f"{name:<44} {count}" for name, count in rows if count]


#: How what was taken of the dialogues is called, field of `Taken` by field.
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
    """Erase what is old enough at `now`; roll it back unless `apply` is set."""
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
    """Erase every dialogue closed before `before`, then the old statistics — all or nothing.

    The dialogues are locked for the time of the transaction: a turn that arrives for one of
    them at this moment waits, and then finds it gone.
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
            # Erased by an earlier run and kept for its ticket: not spoken of twice.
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
    """Erase the content of one dialogue, in the order its foreign keys allow."""
    taken = Taken()
    # First what could still do something: an action waiting for an operator is taken off.
    taken.approvals_revoked = await _go(
        connection,
        update(Approval)
        .where(Approval.conversation_id == conversation_id, Approval.status == "pending")
        .values(status="revoked", decided_at=now, decided_by=BY, note=REVOKED),
    )
    # A shadow run points at its queue item, and both at the dialogue.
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
    """Run one erasing statement; say how many rows it took."""
    return cast(CursorResult[Any], await connection.execute(statement, parameters)).rowcount


def report(erased: Erased, *, now: datetime, apply: bool) -> str:
    """What a run did, or would do, in as many lines as it takes."""
    head = f"As of {now:%Y-%m-%d %H:%M} UTC."
    if not erased.lines():
        return "\n".join([head, "Nothing to erase."])
    said = "Erased:" if apply else "Would erase:"
    tail = "" if apply else "\n\nDry run: nothing is erased. Run again with --apply to erase."
    return "\n".join([head, said, *erased.lines()]) + tail


async def clean(args: argparse.Namespace) -> tuple[datetime, Erased]:
    """Connect, erase what is old enough as the arguments say, and let go of the database."""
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
