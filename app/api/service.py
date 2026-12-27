"""Что делают маршруты, без HTTP: лимиты, ход, представление диалога."""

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

#: После стольких дней молчания следующее сообщение начинается с чистой истории.
SILENCE = timedelta(days=7)
Decision = Literal["approved", "rejected"]
#: Токен не указывает на человека: каждое решение через API — решение администратора.
ADMIN = "admin"


def now_utc() -> datetime:
    return datetime.now(UTC)


@dataclass
class Turn:
    """Ход, прошедший проверки. Диалог остаётся занятым до последнего события хода."""

    source: AsyncIterator[Event]
    lock: ConversationLock
    conversation_id: str
    #: Рублей за доллар: интерфейс показывает стоимость хода в рублях.
    rub_per_usd: float

    async def events(self) -> AsyncIterator[Event]:
        try:
            async for event in self.source:
                yield _in_roubles(event, self.rub_per_usd)
        finally:
            await self.lock.release(self.conversation_id)


def _in_roubles(event: Event, rub_per_usd: float) -> Event:
    """Конец хода называет его стоимость и в рублях: учёт хранит доллары, а люди читают
    рубли. Ход, на котором не работала модель, не сообщает суммы в долларах и не стоит ничего."""
    if event.type != "done":
        return event
    return Event("done", {**event.data, "cost_rub": event.data.get("cost_usd", 0.0) * rub_per_usd})


class ChatService:
    def __init__(self, context: AppContext, *, now: Callable[[], datetime] = now_utc) -> None:
        self.context = context
        self.now = now

    # --- Диалоги ---

    async def create(self, *, user_id: str | None, ip: str | None, locale: str) -> Conversation:
        limit = self.context.settings.limits.conversations_per_minute_per_ip
        await self._within(
            f"ratelimit:ip:{_ip_key(ip)}:create",
            limit,
            "too_many_conversations",
            texts.LIMIT_IP,
        )
        # Без учётной записи диалог принадлежит случайному имени, которое никто другой не подберёт.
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
        """Проверить лимиты и бюджет, занять диалог и сообщить, как пойдёт ход."""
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
        # Потолки расходов читаются из Postgres, поэтому действуют даже без Redis.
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
                # Диалог больше никто не держит: бот забирает его обратно.
                await self.context.store.set_scenario(conversation_id, None, status="active")
                conversation.status = "active"
            fresh = self.now() - conversation.last_active_at > SILENCE
            if fresh:
                await self.context.orchestrator.reset(conversation)
                # Сброс изменил диалог; ход начинается с того, что теперь в хранилище.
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
        """Диалог в том виде, как его показывает интерфейс:
        сам диалог, открытый сценарий, его ожидание."""
        conversation = await self._conversation(conversation_id)
        ticket = await self.context.store.open_ticket(conversation_id)
        try:
            paused = await self.context.orchestrator.open_scenario(conversation)
        except StaleScenario:
            # Следующее сообщение попросит клиента начать заново; ожидание не показывается.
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
        """Закрыть открытый сценарий; следующее сообщение начнётся с нуля."""
        conversation = await self._conversation(conversation_id)
        key = str(conversation_id)
        await self._claim(key)
        try:
            closed = await self.context.orchestrator.reset(conversation)
        finally:
            await self.context.lock.release(key)
        return {"reset": closed}

    # --- Оператор ---

    async def approvals(self) -> list[dict[str, Any]]:
        """Очередь одобрений в ожидании решения; просроченные закрываются здесь."""
        rows = await self.context.store.pending_approvals()
        for row in rows:
            if row.expires_at <= self.now():
                await self.context.store.revoke_approval(row.id, "time ran out", status="expired")
        return [_approval_view(row) for row in rows if row.expires_at > self.now()]

    async def decide(
        self, approval_id: UUID, decision: Decision, *, note: str | None
    ) -> dict[str, Any]:
        """Записать решение оператора и дать сценарию продолжиться с ним."""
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
        """Тикет вместе с диалогом, из которого он вышел,
        включая сообщения после передачи оператору."""
        ticket = await self._ticket(ticket_id)
        rows = await self.context.store.messages(ticket.conversation_id)
        return {
            **_ticket_view(ticket),
            "transcript": ticket.transcript,
            "messages": [_message_view(row) for row in rows],
        }

    async def release_ticket(self, ticket_id: UUID) -> dict[str, Any]:
        """Вернуть диалог боту."""
        await self._ticket(ticket_id)
        try:
            ticket = await self.context.store.release_ticket(ticket_id, by=ADMIN)
        except StoreError as error:
            raise ApiError(409, "not_open", str(error)) from None
        return _ticket_view(ticket)

    # --- Внутреннее устройство ---

    async def _receipt(
        self, conversation: Conversation, text: str, ticket: Ticket
    ) -> AsyncIterator[Event]:
        """Диалог держит оператор: сообщение уходит в тикет, а не в граф."""
        number = ticket_number(ticket.id)
        answer = texts.receipt(number)
        await self.context.store.record_turn(
            TurnRecord(
                conversation_id=conversation.id,
                # Здесь сценарий не выполняется; ход записывается
                # под тикетом, к которому он относится.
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
        """Учесть запрос в его окне; отказать с 429, когда окно заполнено."""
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
    """Чем закончилось решение оператора — по событиям хода, который оно вызвало."""
    result: dict[str, Any] = {"outcome": None, "text": "", "ticket_id": None}
    for event in events:
        if event.type == "done":
            result["outcome"] = event.data["outcome"]
        if event.type == "message":
            result["text"] = event.data["text"]
            result["ticket_id"] = event.data.get("ticket_id")
    return result
