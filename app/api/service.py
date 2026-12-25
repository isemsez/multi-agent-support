"""What the routes do, without HTTP: the limits, the turn, the view of a conversation."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID, uuid4

import structlog

from app.api.errors import ApiError
from app.context import AppContext
from app.guardrails.pii import redact
from app.orchestrator import texts
from app.orchestrator.events import Event
from app.orchestrator.runner import StaleScenario
from app.state.models import Approval, Conversation, Message, Ticket
from app.state.redis import ConversationBusy, ConversationLock
from app.state.repositories import NewMessage, StoreError, TurnRecord, ticket_number

log = structlog.get_logger(__name__)

#: After this many days of silence the next message starts with a clean history.
SILENCE = timedelta(days=7)
Decision = Literal["approved", "rejected"]
#: The token names nobody: every decision through the API is the administrator's.
ADMIN = "admin"


def now_utc() -> datetime:
    return datetime.now(UTC)


@dataclass
class Turn:
    """A turn that has passed the checks. The conversation stays taken until its last event."""

    source: AsyncIterator[Event]
    lock: ConversationLock
    conversation_id: str
    #: Roubles for a dollar: the interface reads what the turn cost in roubles.
    rub_per_usd: float

    async def events(self) -> AsyncIterator[Event]:
        try:
            async for event in self.source:
                yield _in_roubles(event, self.rub_per_usd)
        finally:
            await self.lock.release(self.conversation_id)


def _in_roubles(event: Event, rub_per_usd: float) -> Event:
    """The end of a turn says its cost in roubles as well: the ledger keeps dollars, people read
    roubles. A turn that ran no model says nothing in dollars, and costs nothing."""
    if event.type != "done":
        return event
    return Event("done", {**event.data, "cost_rub": event.data.get("cost_usd", 0.0) * rub_per_usd})


class ChatService:
    def __init__(self, context: AppContext, *, now: Callable[[], datetime] = now_utc) -> None:
        self.context = context
        self.now = now

    # --- Conversations ---

    async def create(self, *, user_id: str | None, ip: str | None, locale: str) -> Conversation:
        limit = self.context.settings.limits.conversations_per_minute_per_ip
        await self._within(
            f"ratelimit:ip:{_ip_key(ip)}:create",
            limit,
            "too_many_conversations",
            texts.LIMIT_IP,
        )
        # Without an account the dialogue belongs to a random name nobody else can guess.
        name = (user_id or f"anon-{uuid4().hex}")[:128]
        conversation = await self.context.store.create_conversation(
            user_id=name, locale=locale, client_ip=ip
        )
        variant = await self.context.variant_for(conversation.id)
        if variant != conversation.variant:
            await self.context.store.set_variant(conversation.id, variant)
            conversation.variant = variant
        log.info(
            "dialogue.created", conversation_id=str(conversation.id), variant=conversation.variant
        )
        return conversation

    async def start(self, conversation_id: UUID, text: str, *, ip: str | None) -> Turn:
        """Check the limits and the budget, take the conversation, and say how the turn runs."""
        conversation = await self._conversation(conversation_id)
        settings = self.context.settings
        limits, budget = settings.limits, settings.budget
        await self._within(
            f"ratelimit:conv:{conversation_id}",
            limits.messages_per_minute_per_conversation,
            "too_many_messages",
            texts.LIMIT_MESSAGES,
        )
        if (conversation.turn_count or 0) >= limits.max_turns_per_conversation:
            raise ApiError(429, "turn_limit", texts.LIMIT_TURNS)
        await self._within(
            f"ratelimit:ip:{_ip_key(ip)}",
            limits.turns_per_minute_per_ip,
            "too_many_requests",
            texts.LIMIT_IP,
        )
        # The spend ceilings are read from Postgres, so they hold even when Redis is away.
        spent = Decimal(str(conversation.cost_usd or 0))
        if spent >= Decimal(str(budget.max_cost_per_conversation_usd)):
            raise ApiError(429, "budget_exhausted", texts.LIMIT_COST)
        hour = await self.context.store.cost_since(self.now() - timedelta(hours=1))
        if hour >= Decimal(str(budget.max_cost_per_hour_usd)):
            raise ApiError(429, "spend_paused", texts.LIMIT_SPEND)

        key = str(conversation_id)
        try:
            await self.context.lock.claim(key)
        except ConversationBusy:
            raise ApiError(409, "busy", texts.BUSY) from None
        try:
            if conversation.status == "escalated":
                ticket = await self.context.store.open_ticket(conversation_id)
                if ticket is not None:
                    return Turn(
                        self._receipt(conversation, text, ticket),
                        self.context.lock,
                        key,
                        rub_per_usd=self.context.pricing.rub_per_usd,
                    )
                # Nobody is holding the dialogue any more: the bot takes it back.
                await self.context.store.set_scenario(conversation_id, None, status="active")
                conversation.status = "active"
            fresh = self.now() - conversation.last_active_at > SILENCE
            if fresh:
                await self.context.orchestrator.reset(conversation)
                # The reset changed the conversation; the turn starts from what is stored now.
                conversation = await self._conversation(conversation_id)
            release = await self.context.release_of(conversation)
            log.info(
                "turn.started",
                conversation_id=str(conversation_id),
                variant=release.variant,
                resumed=conversation.current_scenario_id is not None,
            )
            return Turn(
                self.context.orchestrator.run(conversation, text, release=release, fresh=fresh),
                self.context.lock,
                key,
                rub_per_usd=self.context.pricing.rub_per_usd,
            )
        except BaseException:
            await self.context.lock.release(key)
            raise

    async def state(self, conversation_id: UUID) -> dict[str, Any]:
        """The conversation as the interface shows it: the dialogue, the open scenario, its wait."""
        conversation = await self._conversation(conversation_id)
        ticket = await self.context.store.open_ticket(conversation_id)
        try:
            paused = await self.context.orchestrator.open_scenario(conversation)
        except StaleScenario:
            # The next message asks the customer to start over; nothing is shown as waiting.
            paused = None
        return {
            "id": conversation.id,
            "status": conversation.status,
            "user_id": conversation.user_id,
            "variant": conversation.variant,
            "turn_count": conversation.turn_count or 0,
            "cost_usd": float(conversation.cost_usd or 0),
            "created_at": conversation.created_at,
            "last_active_at": conversation.last_active_at,
            "messages": [
                _message_view(row) for row in await self.context.store.messages(conversation_id)
            ],
            "ticket_id": ticket_number(ticket.id) if ticket is not None else None,
            "scenario": None
            if paused is None
            else {
                "id": paused.scenario_id,
                "status": paused.status,
                "intent": paused.intent,
                "slots": paused.slots,
                "question": paused.question.model_dump() if paused.question else None,
            },
        }

    async def reset(self, conversation_id: UUID) -> dict[str, Any]:
        """Close the open scenario; the next message starts from nothing."""
        conversation = await self._conversation(conversation_id)
        key = str(conversation_id)
        await self._claim(key)
        try:
            closed = await self.context.orchestrator.reset(conversation)
        finally:
            await self.context.lock.release(key)
        return {"reset": closed}

    # --- Operator ---

    async def approvals(self) -> list[dict[str, Any]]:
        """The queue of approvals waiting for a decision; ones that timed out are closed here."""
        rows = await self.context.store.pending_approvals()
        for row in rows:
            if row.expires_at <= self.now():
                await self.context.store.revoke_approval(row.id, "time ran out", status="expired")
        return [_approval_view(row) for row in rows if row.expires_at > self.now()]

    async def decide(
        self, approval_id: UUID, decision: Decision, *, note: str | None
    ) -> dict[str, Any]:
        """Record the operator's decision and let the scenario go on with it."""
        approval = await self.context.store.approval(approval_id)
        if approval is None:
            raise ApiError(404, "not_found", "Заявка не найдена.")
        if approval.status != "pending" or approval.expires_at <= self.now():
            if approval.status == "pending":
                await self.context.store.revoke_approval(
                    approval_id, "time ran out", status="expired"
                )
            raise ApiError(409, "not_pending", "Заявка уже не активна.")
        conversation = await self._conversation(approval.conversation_id)
        key = str(conversation.id)
        await self._claim(key)
        try:
            await self.context.store.decide_approval(approval_id, decision, by=ADMIN, note=note)
            release = await self.context.release_of(conversation)
            events = [
                event
                async for event in self.context.orchestrator.decide(
                    conversation, approval_id, decision, by=ADMIN, note=note, release=release
                )
            ]
        finally:
            await self.context.lock.release(key)
        return _result_of(events)

    async def tickets(self, *, status: str | None) -> list[dict[str, Any]]:
        return [
            _ticket_view(row) for row in await self.context.store.tickets(status=status, limit=100)
        ]

    async def ticket(self, ticket_id: UUID) -> dict[str, Any]:
        """A ticket with the dialogue it came from, the messages after the handover included."""
        ticket = await self._ticket(ticket_id)
        rows = await self.context.store.messages(ticket.conversation_id)
        return {
            **_ticket_view(ticket),
            "transcript": ticket.transcript,
            "messages": [_message_view(row) for row in rows],
        }

    async def release_ticket(self, ticket_id: UUID) -> dict[str, Any]:
        """Hand the dialogue back to the bot."""
        await self._ticket(ticket_id)
        try:
            ticket = await self.context.store.release_ticket(ticket_id, by=ADMIN)
        except StoreError as error:
            raise ApiError(409, "not_open", str(error)) from None
        return _ticket_view(ticket)

    # --- Internals ---

    async def _receipt(
        self, conversation: Conversation, text: str, ticket: Ticket
    ) -> AsyncIterator[Event]:
        """An operator holds the dialogue: the message goes to the ticket, not to the graph."""
        number = ticket_number(ticket.id)
        answer = texts.receipt(number)
        await self.context.store.record_turn(
            TurnRecord(
                conversation_id=conversation.id,
                # No scenario runs here; the turn is filed under the ticket it belongs to.
                scenario_id=conversation.current_scenario_id or f"ticket-{ticket.id}",
                turn_no=(conversation.turn_count or 0) + 1,
                variant=conversation.variant,
                outcome="answered",
                latency_ms=0,
                messages=[
                    NewMessage("user", redact(text).text),
                    NewMessage("assistant", answer, kind="receipt", meta={"ticket_id": number}),
                ],
                scenario_closed=False,
                now=self.now(),
            )
        )
        yield Event(
            "message", {"text": answer, "kind": "receipt", "citations": [], "ticket_id": number}
        )
        yield Event(
            "done",
            {
                "outcome": "answered",
                "latency_ms": 0,
                "ttfb_ms": None,
                "cost_usd": 0.0,
                "llm_calls": 0,
                "scenario_closed": False,
                "ticket_id": number,
            },
        )

    async def _conversation(self, conversation_id: UUID) -> Conversation:
        conversation = await self.context.store.conversation(conversation_id)
        if conversation is None:
            raise ApiError(404, "not_found", "Диалог не найден.")
        return conversation

    async def _ticket(self, ticket_id: UUID) -> Ticket:
        ticket = await self.context.store.ticket(ticket_id)
        if ticket is None:
            raise ApiError(404, "not_found", "Обращение не найдено.")
        return ticket

    async def _claim(self, key: str) -> None:
        try:
            await self.context.lock.claim(key)
        except ConversationBusy:
            raise ApiError(409, "busy", texts.BUSY) from None

    async def _within(self, key: str, limit: int, code: str, message: str) -> None:
        """Count the request in its window; refuse with 429 when the window is full."""
        if self.context.limiter is None:
            return
        result = await self.context.limiter.hit(key, limit)
        if result.degraded:
            log.warning("rate_limits.degraded", reason="redis away")
        if not result.allowed:
            log.info("turn.rejected", code=code)
            raise ApiError(429, code, message)


def _ip_key(ip: str | None) -> str:
    return (ip or "unknown").replace(":", "-")[:64]


def _message_view(row: Message) -> dict[str, Any]:
    meta = row.meta or {}
    return {
        "role": row.role,
        "content": row.content,
        "kind": row.kind,
        "citations": meta.get("citations", []),
        "ticket_id": meta.get("ticket_id"),
        "created_at": row.created_at,
    }


def _approval_view(row: Approval) -> dict[str, Any]:
    return {
        "id": row.id,
        "conversation_id": row.conversation_id,
        "scenario_id": row.scenario_id,
        "action": row.action,
        "status": row.status,
        "requested_at": row.requested_at,
        "expires_at": row.expires_at,
        "decided_at": row.decided_at,
        "decided_by": row.decided_by,
        "note": row.note,
        "comments": (row.comments or {}).get("items", []),
    }


def _ticket_view(row: Ticket) -> dict[str, Any]:
    return {
        "id": row.id,
        "number": ticket_number(row.id),
        "conversation_id": row.conversation_id,
        "scenario_id": row.scenario_id,
        "reason": row.reason,
        "summary": row.summary,
        "status": row.status,
        "created_at": row.created_at,
        "released_at": row.released_at,
    }


def _result_of(events: list[Event]) -> dict[str, Any]:
    """How the operator's decision ended, from the events of the turn it caused."""
    result: dict[str, Any] = {"outcome": None, "text": "", "ticket_id": None}
    for event in events:
        if event.type == "done":
            result["outcome"] = event.data["outcome"]
        if event.type == "message":
            result["text"] = event.data["text"]
            result["ticket_id"] = event.data.get("ticket_id")
    return result
