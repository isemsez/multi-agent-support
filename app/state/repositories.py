"""Persistence of the dialogue: conversations, messages, turn statistics, tickets, approvals, audit.

One `Store` owns every query the orchestrator and the API need; the graph nodes touch nothing else.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, cast
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.engine import CursorResult

from app.orchestrator.state import HistoryMessage, TurnDone
from app.state.db import Database
from app.state.models import (
    Approval,
    AuditLog,
    Conversation,
    Flag,
    Message,
    RolloutEvent,
    ShadowQueueItem,
    ShadowRun,
    Ticket,
    TurnStat,
)

HISTORY_LIMIT = 20


class StoreError(Exception):
    """The store refused an operation that the caller assumed possible."""


class NotFound(StoreError):
    pass


class NotPending(StoreError):
    """The approval was already decided or is gone; a second decision would change nothing."""


def ticket_number(ticket_id: uuid.UUID) -> str:
    """What the customer sees and quotes: short, readable, not the row identifier."""
    return f"SR-{ticket_id.hex[:8].upper()}"


@dataclass(frozen=True, slots=True)
class NewMessage:
    role: str
    content: str
    kind: str | None = None
    meta: dict[str, Any] | None = None


@dataclass(slots=True)
class TurnRecord:
    """What one turn leaves behind; `Store.record_turn` writes it in a single transaction."""

    conversation_id: uuid.UUID
    scenario_id: str
    turn_no: int
    variant: str
    outcome: str
    latency_ms: int
    messages: list[NewMessage] = field(default_factory=list)
    intent: str | None = None
    escalation_reason: str | None = None
    ttfb_ms: int | None = None
    qa_mode: str | None = None
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: Decimal = Decimal(0)
    tool_errors: int = 0
    models: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    unclear_count: int = 0
    #: The scenario reached a terminal status: the conversation has no open scenario any more.
    scenario_closed: bool = False
    conversation_status: str | None = None
    now: datetime | None = None


@dataclass(frozen=True, slots=True)
class QueuedTurn:
    """A live turn in line for the shadow worker."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    scenario_id: str
    turn_no: int
    #: The live turn as it was queued: a `TurnDone`, as JSON.
    input: dict[str, Any]
    created_at: datetime


class Store:
    #: Whether what is written through this store is kept. A replay may run only over a store
    #: that keeps nothing.
    keeps_writes: bool = True

    def __init__(self, db: Database) -> None:
        self._db = db

    # Conversations

    async def create_conversation(
        self,
        *,
        user_id: str,
        variant: str = "stable",
        locale: str = "ru",
        channel: str = "web",
        client_ip: str | None = None,
    ) -> Conversation:
        conversation = Conversation(
            user_id=user_id, variant=variant, locale=locale, channel=channel, client_ip=client_ip
        )
        async with self._db.session() as session:
            session.add(conversation)
            await session.commit()
        return conversation

    async def conversation(self, conversation_id: uuid.UUID) -> Conversation | None:
        async with self._db.session() as session:
            return await session.get(Conversation, conversation_id)

    async def set_variant(self, conversation_id: uuid.UUID, variant: str) -> None:
        """Give a new dialogue its variant. A later turn takes the variant from the flags."""
        async with self._db.session() as session:
            await session.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id)
                .values(variant=variant)
            )
            await session.commit()

    async def history(
        self, conversation_id: uuid.UUID, *, limit: int = HISTORY_LIMIT
    ) -> list[HistoryMessage]:
        """The last messages of the dialogue, oldest first: by turn, then by time inside it."""
        async with self._db.session() as session:
            rows = (
                await session.execute(
                    select(Message.role, Message.content)
                    .where(Message.conversation_id == conversation_id)
                    .order_by(Message.turn_no.desc(), Message.created_at.desc())
                    .limit(limit)
                )
            ).all()
        return [HistoryMessage(role=role, content=content) for role, content in reversed(rows)]

    async def messages(self, conversation_id: uuid.UUID, *, limit: int = 500) -> list[Message]:
        """The stored dialogue, oldest first, with the kind and the sources of each message."""
        async with self._db.session() as session:
            query = (
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.turn_no, Message.created_at)
                .limit(limit)
            )
            return list((await session.scalars(query)).all())

    async def set_scenario(
        self,
        conversation_id: uuid.UUID,
        scenario_id: str | None,
        *,
        status: str | None = None,
    ) -> None:
        async with self._db.session() as session:
            values: dict[str, Any] = {"current_scenario_id": scenario_id}
            if status is not None:
                values["status"] = status
                if status != "escalated":
                    values["released_at"] = None
            await session.execute(
                update(Conversation).where(Conversation.id == conversation_id).values(**values)
            )
            await session.commit()

    async def record_turn(self, record: TurnRecord) -> None:
        now = record.now or datetime.now(UTC)
        async with self._db.session() as session:
            conversation = await session.get(Conversation, record.conversation_id)
            if conversation is None:
                raise NotFound(f"conversation {record.conversation_id} does not exist")
            # One timestamp for the turn, a microsecond more per message: the order inside a
            # turn must not depend on the clock or on a random identifier.
            session.add_all(
                Message(
                    conversation_id=record.conversation_id,
                    turn_no=record.turn_no,
                    role=message.role,
                    content=message.content,
                    kind=message.kind,
                    meta=message.meta,
                    created_at=now + timedelta(microseconds=index),
                )
                for index, message in enumerate(record.messages)
            )
            session.add(
                TurnStat(
                    conversation_id=record.conversation_id,
                    scenario_id=record.scenario_id,
                    turn_no=record.turn_no,
                    variant=record.variant,
                    intent=record.intent,
                    outcome=record.outcome,
                    escalation_reason=record.escalation_reason,
                    latency_ms=record.latency_ms,
                    ttfb_ms=record.ttfb_ms,
                    qa_mode=record.qa_mode,
                    llm_calls=record.llm_calls,
                    tokens_in=record.tokens_in,
                    tokens_out=record.tokens_out,
                    cost_usd=record.cost_usd,
                    tool_errors=record.tool_errors,
                    models={"used": sorted(set(record.models))},
                    prompts={"used": sorted(set(record.prompts))},
                    created_at=now,
                )
            )
            conversation.turn_count = max(conversation.turn_count or 0, record.turn_no)
            conversation.last_active_at = now
            conversation.cost_usd = (conversation.cost_usd or Decimal(0)) + record.cost_usd
            conversation.unclear_count = record.unclear_count
            conversation.current_scenario_id = (
                None if record.scenario_closed else record.scenario_id
            )
            if record.conversation_status is not None:
                conversation.status = record.conversation_status
            await session.commit()

    async def cost_of_conversation(self, conversation_id: uuid.UUID) -> Decimal:
        async with self._db.session() as session:
            total = await session.scalar(
                select(func.coalesce(func.sum(TurnStat.cost_usd), 0)).where(
                    TurnStat.conversation_id == conversation_id
                )
            )
        return Decimal(str(total or 0))

    async def cost_since(self, since: datetime) -> Decimal:
        """Spending of every conversation since `since`: the hourly budget reads it."""
        async with self._db.session() as session:
            total = await session.scalar(
                select(func.coalesce(func.sum(TurnStat.cost_usd), 0)).where(
                    TurnStat.created_at >= since
                )
            )
        return Decimal(str(total or 0))

    async def last_outcomes(self, *, variant: str, since: datetime, limit: int) -> list[str]:
        """The outcomes of the last turns a variant ran since a moment, newest first."""
        async with self._db.session() as session:
            rows = await session.scalars(
                select(TurnStat.outcome)
                .where(TurnStat.variant == variant, TurnStat.created_at >= since)
                .order_by(TurnStat.created_at.desc(), TurnStat.id)
                .limit(limit)
            )
            return [str(outcome) for outcome in rows.all()]

    # Tickets

    async def create_ticket(
        self,
        conversation_id: uuid.UUID,
        *,
        scenario_id: str,
        reason: str,
        summary: dict[str, Any],
        transcript: str,
    ) -> Ticket:
        ticket = Ticket(
            conversation_id=conversation_id,
            scenario_id=scenario_id,
            reason=reason,
            summary=summary,
            transcript=transcript,
        )
        async with self._db.session() as session:
            session.add(ticket)
            await session.flush()
            await session.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id)
                .values(status="escalated", current_scenario_id=None)
            )
            await session.commit()
        return ticket

    async def open_ticket(self, conversation_id: uuid.UUID) -> Ticket | None:
        """The ticket the conversation is waiting on, if any."""
        async with self._db.session() as session:
            return await session.scalar(
                select(Ticket)
                .where(Ticket.conversation_id == conversation_id, Ticket.status == "open")
                .order_by(Ticket.created_at.desc())
                .limit(1)
            )

    async def ticket(self, ticket_id: uuid.UUID) -> Ticket | None:
        async with self._db.session() as session:
            return await session.get(Ticket, ticket_id)

    async def tickets(self, *, status: str | None = None, limit: int = 50) -> list[Ticket]:
        query = select(Ticket).order_by(Ticket.created_at.desc()).limit(limit)
        if status is not None:
            query = query.where(Ticket.status == status)
        async with self._db.session() as session:
            return list((await session.scalars(query)).all())

    async def release_ticket(self, ticket_id: uuid.UUID, *, by: str) -> Ticket:
        """Hand the dialogue back to the bot: the next message starts a new scenario."""
        async with self._db.session() as session:
            ticket = await session.get(Ticket, ticket_id)
            if ticket is None:
                raise NotFound(f"ticket {ticket_id} does not exist")
            if ticket.status != "open":
                raise StoreError(f"ticket {ticket_id} is {ticket.status}, not open")
            ticket.status = "released"
            ticket.released_at = datetime.now(UTC)
            await session.execute(
                update(Conversation)
                .where(Conversation.id == ticket.conversation_id)
                .values(status="active", current_scenario_id=None)
            )
            await session.commit()
        return ticket

    # Approvals

    async def create_approval(
        self,
        conversation_id: uuid.UUID,
        *,
        scenario_id: str,
        thread_id: str,
        action: dict[str, Any],
        expires_at: datetime,
    ) -> Approval:
        approval = Approval(
            conversation_id=conversation_id,
            scenario_id=scenario_id,
            thread_id=thread_id,
            action=action,
            expires_at=expires_at,
        )
        async with self._db.session() as session:
            session.add(approval)
            await session.commit()
        return approval

    async def approval(self, approval_id: uuid.UUID) -> Approval | None:
        async with self._db.session() as session:
            return await session.get(Approval, approval_id)

    async def pending_approvals(self) -> list[Approval]:
        async with self._db.session() as session:
            return list(
                (
                    await session.scalars(
                        select(Approval)
                        .where(Approval.status == "pending")
                        .order_by(Approval.requested_at)
                    )
                ).all()
            )

    async def decide_approval(
        self,
        approval_id: uuid.UUID,
        decision: Literal["approved", "rejected"],
        *,
        by: str,
        note: str | None = None,
    ) -> Approval:
        """Record an operator's decision. Only a pending approval can be decided."""
        async with self._db.session() as session:
            approval = await session.get(Approval, approval_id, with_for_update=True)
            if approval is None:
                raise NotFound(f"approval {approval_id} does not exist")
            if approval.status != "pending":
                raise NotPending(f"approval {approval_id} is {approval.status}")
            approval.status = decision
            approval.decided_at = datetime.now(UTC)
            approval.decided_by = by
            approval.note = note
            await session.commit()
        return approval

    async def add_approval_comment(self, approval_id: uuid.UUID, text: str) -> None:
        """A message the customer sent while the operator is deciding."""
        async with self._db.session() as session:
            approval = await session.get(Approval, approval_id)
            if approval is None:
                raise NotFound(f"approval {approval_id} does not exist")
            items = list((approval.comments or {}).get("items", []))
            items.append({"at": datetime.now(UTC).isoformat(), "text": text})
            approval.comments = {"items": items}
            await session.commit()

    async def revoke_approval(
        self,
        approval_id: uuid.UUID,
        reason: str,
        *,
        status: Literal["revoked", "expired"] = "revoked",
    ) -> bool:
        """Withdraw a pending approval: the action will not run."""
        async with self._db.session() as session:
            approval = await session.get(Approval, approval_id)
            if approval is None or approval.status != "pending":
                return False
            approval.status = status
            approval.decided_at = datetime.now(UTC)
            approval.note = reason
            await session.commit()
        return True

    # Audit

    async def audit(
        self,
        event_type: str,
        *,
        conversation_id: uuid.UUID | None = None,
        scenario_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        async with self._db.session() as session:
            session.add(
                AuditLog(
                    conversation_id=conversation_id,
                    scenario_id=scenario_id,
                    event_type=event_type,
                    payload=payload,
                )
            )
            await session.commit()

    async def audit_trail(self, conversation_id: uuid.UUID) -> Sequence[AuditLog]:
        """What happened to a dialogue, in the order it happened in — by the number of arrival,
        for the clock cannot be trusted to keep one."""
        async with self._db.session() as session:
            return (
                await session.scalars(
                    select(AuditLog)
                    .where(AuditLog.conversation_id == conversation_id)
                    .order_by(AuditLog.position)
                )
            ).all()

    # Release flags and their journal

    async def flag(self, key: str) -> dict[str, Any] | None:
        """The flag as it was set; `None` when nobody set it."""
        async with self._db.session() as session:
            row = await session.get(Flag, key)
            return dict(row.value) if row is not None and row.value is not None else None

    async def set_flag(
        self, key: str, value: dict[str, Any], *, by: str, kind: str, event: dict[str, Any]
    ) -> None:
        """Change a flag and write its line in the journal, in one transaction."""
        async with self._db.session() as session:
            row = await session.get(Flag, key, with_for_update=True)
            now = datetime.now(UTC)
            if row is None:
                session.add(Flag(key=key, value=dict(value), updated_at=now, updated_by=by))
            else:
                row.value = dict(value)
                row.updated_at = now
                row.updated_by = by
            session.add(
                RolloutEvent(kind=kind, detail={"key": key, "value": value, **event, "by": by})
            )
            await session.commit()

    async def rollout_events(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """The journal of flags and rollbacks, the last first, in the order they were written."""
        async with self._db.session() as session:
            rows = (
                await session.scalars(
                    select(RolloutEvent).order_by(RolloutEvent.position.desc()).limit(limit)
                )
            ).all()
        return [
            {
                "kind": row.kind,
                "detail": row.detail,
                "at": row.created_at,
            }
            for row in rows
        ]

    async def journal(self, kind: str, detail: dict[str, Any], *, by: str) -> None:
        """Write a line in the journal of what is not a flag, the index of the knowledge base."""
        async with self._db.session() as session:
            session.add(RolloutEvent(kind=kind, detail={**detail, "by": by}))
            await session.commit()

    # The shadow queue

    async def enqueue_shadow(self, done: TurnDone) -> None:
        """Put a finished live turn in line for the shadow worker."""
        live = done.input.session
        async with self._db.session() as session:
            session.add(
                ShadowQueueItem(
                    conversation_id=UUID(live.conversation_id),
                    scenario_id=live.scenario_id,
                    turn_no=done.input.turn.number,
                    input=done.model_dump(mode="json"),
                )
            )
            await session.commit()

    async def claim_shadow(self) -> QueuedTurn | None:
        """Take the first turn in line and mark it running. Two takers never get the same one.

        First in line is the lowest number of arrival, not the earliest clock reading: the turns
        of a dialogue come in the order they were made, whatever the clock did in between.
        """
        async with self._db.session() as session:
            first = (
                select(ShadowQueueItem.id)
                .where(ShadowQueueItem.status == "queued")
                .order_by(ShadowQueueItem.position)
                .limit(1)
                .with_for_update(skip_locked=True)
                .scalar_subquery()
            )
            row = (
                await session.execute(
                    update(ShadowQueueItem)
                    .where(ShadowQueueItem.id == first)
                    .values(status="running", started_at=func.now())
                    .returning(ShadowQueueItem)
                )
            ).scalar_one_or_none()
            await session.commit()
        return _queued(row) if row is not None else None

    async def finish_shadow(
        self,
        item: QueuedTurn,
        *,
        status: str,
        candidate: dict[str, Any],
        diff: dict[str, Any],
    ) -> None:
        """Store what the replay came to and close the item, in one transaction."""
        async with self._db.session() as session:
            session.add(
                ShadowRun(
                    queue_id=item.id,
                    conversation_id=item.conversation_id,
                    turn_no=item.turn_no,
                    live={
                        "variant": item.input.get("release", {}).get("variant"),
                        "figures": dict(item.input.get("figures") or {}),
                    },
                    candidate=candidate,
                    diff=diff,
                )
            )
            await session.execute(
                update(ShadowQueueItem)
                .where(ShadowQueueItem.id == item.id)
                .values(status=status, completed_at=func.now())
            )
            await session.commit()

    async def shadow_runs(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """The replays that were run, the last first: the live turn and what the replay did.

        In the order the turns came in line, which is the order they were replayed in — and not
        by the clock, which can put a run made later before one made earlier.
        """
        async with self._db.session() as session:
            rows = (
                await session.scalars(
                    select(ShadowRun)
                    .join(ShadowQueueItem, ShadowRun.queue_id == ShadowQueueItem.id)
                    .order_by(ShadowQueueItem.position.desc())
                    .limit(limit)
                )
            ).all()
        return [
            {
                "conversation_id": row.conversation_id,
                "turn_no": row.turn_no,
                "live": row.live,
                "candidate": row.candidate,
                "diff": row.diff,
                "at": row.created_at,
            }
            for row in rows
        ]

    async def abandon_shadow(self, item_id: uuid.UUID) -> None:
        """Close an item whose run could not be recorded, so that it is not left as running."""
        async with self._db.session() as session:
            await session.execute(
                update(ShadowQueueItem)
                .where(ShadowQueueItem.id == item_id)
                .values(status="failed", completed_at=func.now())
            )
            await session.commit()

    async def requeue_shadow(self) -> int:
        """Put back every item left running: the worker that took them is gone."""
        async with self._db.session() as session:
            result = cast(
                CursorResult[Any],
                await session.execute(
                    update(ShadowQueueItem)
                    .where(ShadowQueueItem.status == "running")
                    .values(status="queued", started_at=None)
                ),
            )
            await session.commit()
        return int(result.rowcount or 0)

    async def shadow_backlog(self) -> dict[str, int]:
        """How many items are in line for the shadow worker or in its hand, by status."""
        async with self._db.session() as session:
            rows = await session.execute(
                select(ShadowQueueItem.status, func.count())
                .where(ShadowQueueItem.status.in_(("queued", "running")))
                .group_by(ShadowQueueItem.status)
            )
        return {status: count for status, count in rows.all()}


def _queued(row: ShadowQueueItem) -> QueuedTurn:
    return QueuedTurn(
        id=row.id,
        conversation_id=row.conversation_id,
        scenario_id=row.scenario_id,
        turn_no=row.turn_no,
        input=dict(row.input),
        created_at=row.created_at,
    )


def transcript(messages: Sequence[HistoryMessage], *, limit: int = 12) -> str:
    """The tail of the dialogue as a ticket shows it."""
    spoken = [item for item in messages if item.role in ("user", "assistant")]
    return "\n".join(f"{item.role.upper()}: {item.content[:500]}" for item in spoken[-limit:])


__all__ = [
    "NewMessage",
    "NotFound",
    "NotPending",
    "QueuedTurn",
    "Store",
    "StoreError",
    "TurnRecord",
    "ticket_number",
    "transcript",
]
