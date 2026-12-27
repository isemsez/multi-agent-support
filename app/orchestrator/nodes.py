"""Узлы графа. Каждый возвращает то, что меняет; побочные эффекты идут только через runtime.

Узел, который приостанавливается, сначала вызывает `interrupt()` и до этого
ничего не отправляет. При возобновлении узел выполняется заново с самого
начала, поэтому всё, что сделано до interrupt, было бы сделано дважды.

Узел либо возвращает свои изменения, и рёбра графа выбирают, что дальше,
либо возвращает `Command` со следующим узлом — и не имеет собственных рёбер.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal, cast
from uuid import UUID

import structlog
from langgraph.config import get_stream_writer
from langgraph.types import Command, interrupt
from opentelemetry.trace import Span
from pydantic import BaseModel

from app.guardrails.action_policy import ActionRefused, Proof, authorize, fingerprint
from app.guardrails.pii import has_card_number
from app.integrations.errors import CUSTOMER_WORDS, ToolError
from app.integrations.tools import ActionResult, idempotency_key
from app.llm.types import LlmError
from app.observability import mark
from app.orchestrator import texts
from app.orchestrator.events import CONFIRM_OPTIONS, FAILURE_OPTIONS
from app.orchestrator.reads import note_read
from app.orchestrator.runtime import Runtime
from app.orchestrator.state import (
    CLOSED_BOOK,
    Approval,
    Citation,
    Confirmation,
    DecisionSource,
    Draft,
    Escalation,
    EscalationReason,
    Failure,
    HistoryMessage,
    PendingAction,
    QaCheck,
    QaReport,
    Retrieval,
    RetrievedChunk,
    Scenario,
    Slots,
    ToolCall,
    Turn,
    TurnResult,
)
from app.rag.embeddings import EmbeddingError
from app.rag.retrieve import ChunkRef, RetrievalConfig, Retriever
from app.state.repositories import ticket_number

log = structlog.get_logger(__name__)

#: Узел читает состояние как обычный словарь; разделы — модели, сохранённые в нём.
State = dict[str, Any]

Writer = Callable[[dict[str, Any]], None]
TERMINAL_STATUSES = frozenset({"done", "escalated", "cancelled"})
#: Если ход завершается, пока сценарий находится здесь, значит, сценарий доведён до конца.
IN_PROGRESS_STATUSES = frozenset(
    {"classifying", "retrieving", "generating", "checking", "executing"}
)
REQUIRED_SLOTS: dict[str, tuple[str, ...]] = {
    "order_status": ("order_id",),
    "cancel": ("order_id",),
    "refund": ("order_id", "reason"),
}
#: Куда уходит повтор неудавшегося чтения.
FAILURE_ROUTE = {
    "get_order": "get_order",
    "check_eligibility": "check_eligibility",
    "retrieve": "refetch",
}
MAX_FAILURE_ROUNDS = 2
MAX_UNCLEAR_ANSWERS = 2
MAX_ANSWER_CHARS = 4000
CITATION = re.compile(r"\[(\d{1,2})\]")
CYRILLIC = re.compile(r"[А-Яа-яЁё]")

RECOMMENDATION: dict[str, str] = {
    "USER_REQUESTED": "Клиент просит человека: продолжить диалог в этом чате.",
    "UNCLEAR_REQUEST": "Запрос не распознан дважды: уточнить, что нужно клиенту.",
    "NO_RELEVANT_POLICY": "В базе знаний нет ответа: ответить вручную и пополнить базу.",
    "UNGROUNDED_ANSWER": "Ответ модели не подтверждён базой: ответить вручную.",
    "GUARDRAIL": "Сработала защита: проверить состояние сценария и заказа.",
    "TOOL_FAILURE": "Сервис недоступен: выполнить запрос клиента вручную.",
    "OUTCOME_UNKNOWN": "Результат действия неизвестен: проверить в сервисе и сообщить клиенту.",
}


class ConfirmationReply(BaseModel):
    #: Решено правилами до возобновления графа; `None` оставляет чтение узлу.
    decision: Literal["confirm", "decline", "escalate"] | None = None
    text: str = ""


class FailureReply(BaseModel):
    decision: Literal["retry", "escalate", "stop"] = "retry"
    text: str = ""


class ApprovalReply(BaseModel):
    decision: Literal["approved", "rejected", "user_message", "decline", "escalate", "expired"]
    text: str = ""
    by: str | None = None
    note: str | None = None


@dataclass(slots=True)
class ToolOutcome[T]:
    record: ToolCall
    value: T | None = None
    error: ToolError | None = None


def _ms(started: float) -> int:
    return round((perf_counter() - started) * 1000)


def step(
    name: str, *, announced: bool = True
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Обёртка над узлом: спан для трейса и, если узел
    не приостанавливается, два его события в потоке.

    Спан назван так, как граф знает узел, — именем метода. `name` — подпись, которую
    показывают поток и лог; она короче и одинакова у узлов, которые делают одно и то же.
    """

    def decorate(node: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(node)
        async def wrapped(self: Nodes, state: State) -> Any:
            writer = get_stream_writer()
            started = perf_counter()
            if announced:
                writer({"type": "step", "name": name, "phase": "start"})
            try:
                with self.rt.obs.node(node.__name__, step=name) as span:
                    updates = await node(self, state)
                    _describe(span, updates)
                    return updates
            finally:
                latency = _ms(started)
                if announced:
                    writer({"type": "step", "name": name, "phase": "end", "latency_ms": latency})
                log.info("node.finished", node=node.__name__, step=name, latency_ms=latency)

        return wrapped

    return decorate


#: Что узел положил в состояние, по разделам: что он решил, и никогда — текст для клиента.
DECIDED: dict[str, tuple[str, ...]] = {
    "router": ("intent", "confidence", "source", "wants_human"),
    "scenario": ("intent", "status"),
    "result": ("outcome", "kind"),
    "escalation": ("reason",),
    "confirmation": ("decision", "source"),
    "approval": ("status",),
    "failure": ("tool", "error_code"),
    "qa": ("passed", "groundedness", "regenerated", "failed_checks"),
    "retrieval": ("mode", "relevance", "failed"),
    "draft": ("attempt",),
    "pending_action": ("action", "amount", "currency"),
}


def _describe(span: Span | None, updates: Any) -> None:
    """На спане выполнившегося узла: что он решил."""
    # `Command` может только назвать следующий узел: тогда он ничего не изменил, и сказать нечего.
    decided = cast(
        dict[str, Any], (updates.update or {}) if isinstance(updates, Command) else updates
    )
    attributes: dict[str, Any] = {}
    for section, fields in DECIDED.items():
        value = decided.get(section)
        for field in fields:
            if value is not None and getattr(value, field, None) is not None:
                attributes[f"{section}.{field}"] = getattr(value, field)
    if decided.get("retrieval") is not None:
        attributes["retrieval.chunks"] = len(decided["retrieval"].chunks)
    mark(span, attributes)


def _chunk(ref: ChunkRef) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=str(ref.chunk_id),
        doc_id=ref.doc_id,
        version=ref.version,
        position=ref.position,
        heading_path=ref.heading_path,
        content=ref.content,
        score=ref.score,
        cosine=ref.cosine,
    )


def ready(state: State) -> bool:
    """В состоянии ждёт сообщение для клиента."""
    result = state.get("result")
    return result is not None and bool(result.text)


def answering(state: State) -> bool:
    """Текст отвечает на вопрос, который сценарий задал о своём недостающем слоте."""
    scenario = state["scenario"]
    return (
        scenario.status == "slot_filling"
        and scenario.intent in REQUIRED_SLOTS
        and state["router"].intent in ("other", scenario.intent)
    )


def _declined(
    scenario: Scenario,
    source: DecisionSource,
    rounds: int,
    text: str = texts.DECLINED,
) -> dict[str, Any]:
    return {
        "confirmation": Confirmation(decision="decline", source=source, rounds=rounds),
        "scenario": scenario.model_copy(update={"status": "cancelled"}),
        "result": TurnResult(outcome="declined", text=text),
    }


def escalation_summary(state: State) -> dict[str, Any]:
    """Для оператора: что запрошено, что сделано, что известно, что делать дальше."""
    scenario, slots, turn = state["scenario"], state["slots"], state["turn"]
    order, failure = state.get("order"), state.get("failure")
    reason = state["escalation"].reason
    pending: PendingAction | None = state.get("pending_action")
    return {
        "reason": reason,
        "intent": scenario.intent,
        "request": turn.redacted_text[:300],
        "stage": scenario.status,
        "slots": slots.model_dump(),
        "order": {"order_id": order.order_id, "status": order.status} if order else None,
        "pending_action": (
            {"action": pending.action, "order_id": pending.order_id, "amount": pending.amount}
            if pending
            else None
        ),
        "failure": failure.model_dump() if failure else None,
        "recommended": RECOMMENDATION.get(reason, "Разобраться в ситуации."),
    }


def _transcript(messages: list[HistoryMessage]) -> str:
    spoken = [item for item in messages if item.role in ("user", "assistant")]
    return "\n".join(f"{item.role.upper()}: {item.content[:500]}" for item in spoken[-12:])


def _citations(text: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    seen: dict[int, Citation] = {}
    for number in CITATION.findall(text):
        index = int(number)
        if index not in seen and 1 <= index <= len(chunks):
            chunk = chunks[index - 1]
            seen[index] = Citation(
                index=index,
                doc_id=chunk.doc_id,
                version=chunk.version,
                position=chunk.position,
                heading_path=chunk.heading_path,
            )
    return [seen[index] for index in sorted(seen)]


def _check_knowledge(
    answer: str, question: str, chunks: list[RetrievedChunk], *, cited: bool = True
) -> QaReport:
    """Уровень 1, без модели: форма, цитаты, язык, номера карт.

    С выключенным `cited` — закрытая книга — источник не требуется: цитировать нечего.
    """
    numbers = [int(number) for number in CITATION.findall(answer)]
    checks = [
        QaCheck(name="non_empty", passed=bool(answer.strip())),
        QaCheck(
            name="length", passed=len(answer) <= MAX_ANSWER_CHARS, detail=f"{len(answer)} chars"
        ),
        QaCheck(
            name="citations",
            passed=not cited or (bool(numbers) and all(1 <= n <= len(chunks) for n in numbers)),
        ),
        QaCheck(
            name="language",
            passed=not (CYRILLIC.search(question) and not CYRILLIC.search(answer)),
        ),
        QaCheck(name="card_number", passed=not has_card_number(answer)),
    ]
    return QaReport(checks=checks, passed=all(check.passed for check in checks))


class Nodes:
    def __init__(self, runtime: Runtime) -> None:
        self.rt = runtime

    # --- Старт и маршрутизация ---

    @step("intake")
    async def intake(self, state: State) -> Any:
        turn: Turn = state["turn"]
        session = state["session"]
        if turn.injection:
            # Пишется в лог без текста: сама попытка — факт,
            # который стоит сохранить, сообщение — нет.
            await self.rt.store.audit(
                "injection_attempt",
                conversation_id=UUID(session.conversation_id),
                scenario_id=session.scenario_id,
                payload={"rules": turn.injection, "redacted_text": turn.redacted_text[:300]},
            )
            log.warning("injection.detected", rules=list(turn.injection))
        updates: dict[str, Any] = {
            # Диалог запоминает уже очищенный текст; персональные данные в хранилище не попадают.
            "messages": [HistoryMessage(role="user", content=turn.redacted_text)],
            "result": TurnResult(),
            "qa": QaReport(),
            "draft": Draft(),
            "failure": None,
            "escalation": Escalation(reason="USER_REQUESTED"),
        }
        if has_card_number(turn.text):
            # Номера карт останавливаются здесь: ни один не попадает ни в состояние, ни в лог.
            updates["result"] = TurnResult(
                outcome="blocked", text=texts.CARD_WARNING, kind="fallback"
            )
        return updates

    @step("router")
    async def classify(self, state: State) -> Any:
        started = perf_counter()
        result = await self.rt.agents(state["release"]).router.classify(
            state["turn"].text, state["messages"]
        )
        return {"router": result.model_copy(update={"latency_ms": _ms(started)})}

    @step("retrieval")
    async def prefetch(self, state: State) -> Any:
        return {"retrieval": await self._retrieve(state)}

    @step("retrieval")
    async def refetch(self, state: State) -> Any:
        """Запрошено клиентом после того, как первый поиск не дал результата."""
        return {"retrieval": await self._retrieve(state)}

    async def _retrieve(self, state: State) -> Retrieval:
        turn, release = state["turn"], state["release"]
        # Повтор ищет вопрос, с которого сценарий начался, а не последнее сообщение.
        query = state["retrieval"].query or turn.text
        retrieval = Retrieval(
            query=query, mode=release.rag_mode, min_relevance=release.min_relevance
        )
        if release.rag_mode == CLOSED_BOOK:
            # Закрытая книга: не спрашиваются ни эмбеддинги, ни индекс.
            return retrieval
        config = RetrievalConfig(
            mode=cast(Literal["hybrid", "vector"], release.rag_mode),
            min_relevance=release.min_relevance,
        )
        try:
            async with self.rt.db.session() as session:
                found = await Retriever(self.rt.embedder, config).search(session, query)
        except EmbeddingError:
            # Без эмбеддингов нет, из чего писать ответ; клиент решает, что делать.
            return retrieval.model_copy(update={"failed": True})
        return retrieval.model_copy(
            update={
                "relevance": found.relevance,
                "chunks": [_chunk(ref) for ref in found.chunks],
            }
        )

    @step("route")
    async def orient(self, state: State) -> Any:
        router, turn = state["router"], state["turn"]
        if router.wants_human:
            return {"escalation": Escalation(reason="USER_REQUESTED")}
        if answering(state):
            # Клиент отвечает на вопрос о недостающем слоте.
            return {}
        return {
            # Новый запрос: разделы предыдущего начинаются заново.
            "scenario": Scenario(
                intent=router.intent, status="classifying", started_turn=turn.number
            ),
            "slots": Slots(order_id=router.order_id, reason=router.reason, amount=router.amount),
            "order": None,
            "eligibility": None,
            "pending_action": None,
            "confirmation": Confirmation(),
        }

    # --- Слоты и запросы на чтение ---

    @step("slots")
    async def fill_slots(self, state: State) -> Any:
        scenario, slots, turn = state["scenario"], state["slots"], state["turn"]
        filled = await self.rt.agents(state["release"]).action.fill_slots(
            turn.text,
            scenario.intent or "other",
            slots,
            state["messages"],
            # Сценарий остановился, чтобы о чём-то спросить: текст и есть ответ на этот вопрос.
            answering=scenario.status == "slot_filling",
        )
        required = REQUIRED_SLOTS.get(scenario.intent or "", ())
        missing = next((name for name in required if getattr(filled, name) is None), None)
        if missing is not None:
            return {
                "slots": filled,
                "scenario": scenario.model_copy(update={"status": "slot_filling"}),
                "result": TurnResult(
                    outcome="awaiting_input",
                    text=texts.SLOT_QUESTIONS[missing],
                    kind="question",
                ),
            }
        return {"slots": filled, "scenario": scenario.model_copy(update={"status": "checking"})}

    @step("get_order")
    async def get_order(self, state: State) -> Any:
        slots, scenario, session = state["slots"], state["scenario"], state["session"]
        outcome = await self._tool(
            "get_order",
            self.rt.tools.get_order,
            order_id=slots.order_id or "",
            customer_id=session.user_id,
        )
        if outcome.error is not None:
            return self._read_failed(state, outcome, scenario, slots)
        order = cast(Any, outcome.value)
        updates: dict[str, Any] = {
            "order": order,
            "tool_results": [outcome.record],
            "failure": None,
        }
        if scenario.intent == "cancel" and order.status not in texts.CANCELLABLE_STATUSES:
            updates["result"] = TurnResult(outcome="answered", text=texts.cannot_cancel(order))
            updates["scenario"] = scenario.model_copy(update={"status": "done"})
        return updates

    @step("eligibility")
    async def check_eligibility(self, state: State) -> Any:
        slots, scenario, session = state["slots"], state["scenario"], state["session"]
        outcome = await self._tool(
            "check_eligibility",
            self.rt.tools.check_eligibility,
            order_id=slots.order_id or "",
            customer_id=session.user_id,
            reason=slots.reason,
            amount=slots.amount,
        )
        if outcome.error is not None:
            return self._read_failed(state, outcome, scenario, slots)
        eligibility = cast(Any, outcome.value)
        results = [outcome.record]
        if not eligibility.eligible or eligibility.max_amount <= 0:
            return {
                "eligibility": eligibility,
                "tool_results": results,
                "failure": None,
                "result": TurnResult(outcome="answered", text=texts.policy_reason(eligibility)),
                "scenario": scenario.model_copy(update={"status": "done"}),
            }
        order = state.get("order")
        asked = slots.amount
        if asked is None:
            asked = order.paid_amount if order else eligibility.max_amount
        return {
            "eligibility": eligibility,
            "tool_results": results,
            "failure": None,
            # По умолчанию вся оплаченная сумма, но никогда не выше потолка сервиса.
            "slots": slots.model_copy(
                update={
                    "amount": min(asked, eligibility.max_amount),
                    "capped": asked > eligibility.max_amount,
                }
            ),
        }

    @step("prepare_action")
    async def prepare_action(self, state: State) -> Any:
        scenario, slots, session = state["scenario"], state["slots"], state["session"]
        eligibility, order = state.get("eligibility"), state.get("order")
        order_id = slots.order_id or ""
        if scenario.intent == "refund":
            currency = eligibility.currency if eligibility else (order.currency if order else None)
            pending = PendingAction(
                action="create_refund",
                order_id=order_id,
                reason=slots.reason,
                amount=slots.amount,
                currency=currency,
                fingerprint=fingerprint(
                    "create_refund",
                    order_id,
                    amount=slots.amount,
                    currency=currency,
                    reason=slots.reason,
                ),
                idempotency_key=idempotency_key(
                    session.conversation_id, session.scenario_id, "create_refund"
                ),
                note=texts.cap_note(eligibility) if slots.capped and eligibility else None,
            )
        else:
            pending = PendingAction(
                action="cancel_order",
                order_id=order_id,
                fingerprint=fingerprint("cancel_order", order_id),
                idempotency_key=idempotency_key(
                    session.conversation_id, session.scenario_id, "cancel_order"
                ),
            )
        return {
            "pending_action": pending.model_copy(update={"summary": texts.action_summary(pending)}),
            "scenario": scenario.model_copy(update={"status": "awaiting_confirmation"}),
        }

    # --- Подтверждение ---

    @step("request_confirmation", announced=False)
    async def request_confirmation(self, state: State) -> Any:
        """Interrupt. Вопрос — полезная нагрузка; слой API показывает его один раз."""
        pending = state["pending_action"]
        reply = ConfirmationReply.model_validate(
            interrupt(
                {
                    "kind": "confirmation",
                    "text": texts.confirmation_question(pending),
                    "options": [option.model_dump() for option in CONFIRM_OPTIONS],
                    "action": pending.model_dump(mode="json"),
                }
            )
        )
        return Command(
            goto="read_confirmation",
            update={"confirmation": Confirmation(decision=reply.decision, source="rules")},
        )

    @step("ask_again", announced=False)
    async def ask_again(self, state: State) -> Any:
        """Interrupt. Спрашивают ещё раз, когда ответ не удалось прочитать."""
        pending, confirmation = state["pending_action"], state["confirmation"]
        reply = ConfirmationReply.model_validate(
            interrupt(
                {
                    "kind": "confirmation",
                    "text": texts.ASK_AGAIN,
                    "options": [option.model_dump() for option in CONFIRM_OPTIONS],
                    "action": pending.model_dump(mode="json"),
                }
            )
        )
        return Command(
            goto="read_confirmation",
            update={
                "confirmation": Confirmation(
                    decision=reply.decision, source="rules", rounds=confirmation.rounds
                )
            },
        )

    @step("confirmation")
    async def read_confirmation(self, state: State) -> Any:
        pending, turn, confirmation = state["pending_action"], state["turn"], state["confirmation"]
        scenario = state["scenario"]
        decision, source = confirmation.decision, confirmation.source
        if decision is None:
            reading = await self.rt.agents(state["release"]).action.read_confirmation(
                turn.text, pending
            )
            decision, source = reading.decision, reading.source
        if decision == "confirm":
            return {
                "confirmation": Confirmation(
                    decision="confirm",
                    fingerprint=pending.fingerprint,
                    source=source,
                    rounds=confirmation.rounds,
                ),
                "scenario": scenario.model_copy(update={"status": "executing"}),
            }
        if decision == "decline":
            return _declined(scenario, source, confirmation.rounds)
        if decision == "escalate":
            return {
                "escalation": Escalation(reason="USER_REQUESTED"),
                "confirmation": Confirmation(decision="escalate", source=source),
            }
        if decision == "modify":
            # Новый текст снова проходит через слоты: названное в нём заменяет старое значение.
            return {
                "pending_action": None,
                "confirmation": Confirmation(),
                "scenario": scenario.model_copy(update={"status": "slot_filling"}),
            }
        rounds = confirmation.rounds + 1
        if rounds >= MAX_UNCLEAR_ANSWERS:
            # Два нечитаемых ответа завершают действие: без ясного «да» ничего не выполняется.
            return _declined(scenario, "rules", rounds)
        return {"confirmation": Confirmation(decision=None, source="rules", rounds=rounds)}

    # --- Одобрение оператора ---

    @step("approval")
    async def prepare_approval(self, state: State) -> Any:
        """Выполняется до паузы: строка одобрения существует ровно один раз."""
        pending, session, scenario = state["pending_action"], state["session"], state["scenario"]
        conversation_id = UUID(session.conversation_id)
        approval = await self.rt.store.create_approval(
            conversation_id,
            scenario_id=session.scenario_id,
            thread_id=f"{session.conversation_id}:{session.scenario_id}",
            action=pending.model_dump(mode="json"),
            expires_at=self.rt.now() + self.rt.approval_ttl,
        )
        await self.rt.store.audit(
            "approval_requested",
            conversation_id=conversation_id,
            scenario_id=session.scenario_id,
            payload={
                "approval_id": str(approval.id),
                "action": pending.action,
                "order_id": pending.order_id,
            },
        )
        return {
            "approval": Approval(
                approval_id=str(approval.id), status="pending", expires_at=approval.expires_at
            ),
            "scenario": scenario.model_copy(update={"status": "awaiting_approval"}),
        }

    @step("human_approval", announced=False)
    async def human_approval(self, state: State) -> Any:
        """Interrupt. Решает оператор; сообщения клиента передаются как комментарии."""
        approval, pending = state["approval"], state["pending_action"]
        reply = ApprovalReply.model_validate(
            interrupt(
                {
                    "kind": "human_approval",
                    "text": texts.COMMENT_PASSED if approval.comments else texts.ASKING_OPERATOR,
                    "options": [{"value": "decline", "label": "Отменить действие"}],
                    "action": pending.model_dump(mode="json"),
                    "approval_id": approval.approval_id,
                }
            )
        )
        if reply.decision == "user_message":
            return Command(goto="approval_comment")
        if reply.decision in ("approved", "rejected"):
            return Command(
                goto="approval_decided",
                update={
                    "approval": approval.model_copy(
                        update={"status": reply.decision, "by": reply.by, "note": reply.note}
                    )
                },
            )
        if reply.decision == "escalate":
            return Command(goto="approval_escalated")
        return Command(
            goto="approval_withdrawn",
            update={
                "approval": approval.model_copy(
                    update={"note": "expired" if reply.decision == "expired" else None}
                )
            },
        )

    @step("approval_comment", announced=False)
    async def approval_comment(self, state: State) -> Any:
        approval, turn = state["approval"], state["turn"]
        if approval.approval_id:
            await self.rt.store.add_approval_comment(UUID(approval.approval_id), turn.text)
        return Command(
            goto="human_approval",
            update={"approval": approval.model_copy(update={"comments": approval.comments + 1})},
        )

    @step("approval_withdrawn", announced=False)
    async def approval_withdrawn(self, state: State) -> Any:
        """Действие не выполнится: клиент отозвал его или время на одобрение истекло."""
        approval, scenario = state["approval"], state["scenario"]
        expired = approval.note == "expired"
        if approval.approval_id:
            await self.rt.store.revoke_approval(
                UUID(approval.approval_id),
                "time ran out" if expired else "withdrawn",
                status="expired" if expired else "revoked",
            )
        text = texts.APPROVAL_EXPIRED if expired else texts.DECLINED
        return _declined(scenario, "rules", 0, text)

    @step("approval_escalated", announced=False)
    async def approval_escalated(self, state: State) -> Any:
        approval = state["approval"]
        if approval.approval_id:
            await self.rt.store.revoke_approval(
                UUID(approval.approval_id), "customer asked for a human"
            )
        return Command(goto="escalate", update={"escalation": Escalation(reason="USER_REQUESTED")})

    @step("approval_decided", announced=False)
    async def approval_decided(self, state: State) -> Any:
        approval, scenario, session = state["approval"], state["scenario"], state["session"]
        await self.rt.store.audit(
            "approval_decided",
            conversation_id=UUID(session.conversation_id),
            scenario_id=session.scenario_id,
            payload={
                "approval_id": approval.approval_id,
                "decision": approval.status,
                "by": approval.by,
            },
        )
        if approval.status == "approved":
            return {"scenario": scenario.model_copy(update={"status": "executing"})}
        return {
            "result": TurnResult(outcome="declined", text=texts.operator_refused(approval.note)),
            "scenario": scenario.model_copy(update={"status": "cancelled"}),
        }

    # --- Выполнение ---

    @step("action")
    async def execute_action(self, state: State) -> Any:
        """Единственное место, где выполняется необратимый
        инструмент, — сразу после проверок инварианта I1."""
        pending, session = state["pending_action"], state["session"]
        confirmation, approval, release = state["confirmation"], state["approval"], state["release"]
        scenario = state["scenario"]
        order = state.get("order")
        conversation_id = UUID(session.conversation_id)
        proof = Proof(
            decision=confirmation.decision,
            confirmed_fingerprint=confirmation.fingerprint,
            order_id_read=order.order_id if order else None,
            order_owner=order.customer_id if order else None,
            approval_status=approval.status,
            approval_expires_at=approval.expires_at,
            now=self.rt.now(),
        )
        try:
            authorize(
                pending,
                proof,
                customer_id=session.user_id,
                conversation_id=session.conversation_id,
                scenario_id=session.scenario_id,
                approval_required=release.human_approval_required,
            )
        except ActionRefused as refusal:
            await self.rt.store.audit(
                "action_refused",
                conversation_id=conversation_id,
                scenario_id=session.scenario_id,
                payload={
                    "refusal": refusal.refusal,
                    "action": pending.action,
                    "order_id": pending.order_id,
                },
            )
            log.warning("action.refused", refusal=refusal.refusal, action=pending.action)
            return Command(
                goto="escalate",
                update={
                    "escalation": Escalation(
                        reason="GUARDRAIL", summary=f"refusal: {refusal.refusal}"
                    )
                },
            )
        outcome = await self._tool(pending.action, lambda: self._run(pending, session.user_id))
        results = [outcome.record]
        if outcome.error is not None and outcome.error.transient:
            # Тот же ключ снова: если первая попытка дошла до сервиса, вернётся сохранённый ответ.
            outcome = await self._tool(pending.action, lambda: self._run(pending, session.user_id))
            results.append(outcome.record)
        error = outcome.error
        if error is not None:
            if error.transient:
                await self.rt.store.audit(
                    "action_outcome_unknown",
                    conversation_id=conversation_id,
                    scenario_id=session.scenario_id,
                    payload={
                        "action": pending.action,
                        "order_id": pending.order_id,
                        "detail": error.detail,
                    },
                )
                return Command(
                    goto="escalate",
                    update={
                        "escalation": Escalation(reason="OUTCOME_UNKNOWN"),
                        "tool_results": results,
                    },
                )
            await self.rt.store.audit(
                "action_failed",
                conversation_id=conversation_id,
                scenario_id=session.scenario_id,
                payload={
                    "action": pending.action,
                    "code": error.code,
                    "order_id": pending.order_id,
                },
            )
            return Command(
                goto="qa_gate",
                update={
                    "tool_results": results,
                    "result": TurnResult(outcome="answered", text=texts.business_failure(error)),
                    "scenario": scenario.model_copy(update={"status": "cancelled"}),
                },
            )
        result = cast(ActionResult, outcome.value)
        await self.rt.store.audit(
            "action_executed",
            conversation_id=conversation_id,
            scenario_id=session.scenario_id,
            payload=result.model_dump(mode="json"),
        )
        return Command(
            goto="qa_gate",
            update={
                "tool_results": results,
                "result": TurnResult(
                    outcome="action_created",
                    text=(
                        texts.refund_created(result)
                        if pending.action == "create_refund"
                        else texts.order_cancelled(result)
                    ),
                ),
                "scenario": scenario.model_copy(update={"status": "done"}),
            },
        )

    async def _run(self, pending: PendingAction, customer_id: str) -> ActionResult:
        if pending.action == "create_refund":
            return await self.rt.tools.create_refund(
                pending.order_id,
                customer_id=customer_id,
                amount=pending.amount or 0.0,
                reason=pending.reason or "",
                idempotency_key=pending.idempotency_key,
            )
        return await self.rt.tools.cancel_order(
            pending.order_id, customer_id=customer_id, idempotency_key=pending.idempotency_key
        )

    # --- Ответы из базы знаний ---

    @step("relevance")
    async def relevance_gate(self, state: State) -> Any:
        retrieval, scenario = state["retrieval"], state["scenario"]
        if retrieval.failed:
            return {
                "failure": Failure(
                    tool="retrieve",
                    error_code="SERVICE_UNAVAILABLE",
                    detail="embeddings unavailable",
                ),
                "scenario": scenario.model_copy(update={"status": "waiting_after_failure"}),
            }
        if retrieval.below_threshold:
            # В этот раз сам поиск сработал: прежний сбой остался позади.
            return {"escalation": Escalation(reason="NO_RELEVANT_POLICY"), "failure": None}
        return {"scenario": scenario.model_copy(update={"status": "generating"}), "failure": None}

    @step("answer")
    async def compose_answer(self, state: State) -> Any:
        scenario = state["scenario"]
        if scenario.intent == "order_status":
            text = texts.order_status_answer(state["order"])
            return {
                "draft": Draft(text=text),
                "result": TurnResult(outcome="answered", text=text),
                "scenario": scenario.model_copy(update={"status": "done"}),
            }
        emit = self._delta_writer() if state["release"].qa_mode == "stream" else None
        try:
            text = await self._compose(state, emit=emit)
        except LlmError:
            # Модель недоступна: из базы знаний ничего не написать — дальше отвечает человек.
            return {"escalation": Escalation(reason="TOOL_FAILURE")}
        return {"draft": Draft(text=text, streamed=emit is not None)}

    async def _compose(self, state: State, *, emit: Callable[[str], None] | None) -> str:
        """Ответ на вопрос, который задаёт сценарий, — его пишет агент знаний."""
        retrieval, release = state["retrieval"], state["release"]
        return await self.rt.agents(release).knowledge.compose(
            retrieval.query,
            retrieval.chunks,
            emit=emit,
            closed_book=release.rag_mode == CLOSED_BOOK,
        )

    @step("qa")
    async def qa_gate(self, state: State) -> Any:
        """Перед тем как любой ответ уйдёт к клиенту:
        детерминированные проверки всегда, судья — для знаний."""
        draft, scenario = state["draft"], state["scenario"]
        retrieval = state["retrieval"]
        if scenario.intent != "faq":
            return {
                "qa": QaReport(
                    checks=[QaCheck(name="non_empty", passed=bool(state["result"].text))],
                    passed=True,
                )
            }
        closed_book = state["release"].rag_mode == CLOSED_BOOK
        report = _check_knowledge(
            draft.text, retrieval.query, retrieval.chunks, cited=not closed_book
        )
        if report.passed and not closed_book:
            # Закрытая книга: базы, с которой можно сверить ответ, нет, поэтому нет и судьи.
            verdict = await self.rt.agents(state["release"]).knowledge.judge(
                retrieval.query, draft.text, retrieval.chunks
            )
            report.groundedness = verdict.verdict
            report.passed = verdict.verdict != "unsupported"
        if not report.passed and draft.attempt == 1:
            # Одна повторная генерация, никогда не через поток:
            # испорченный текст нельзя показывать дважды.
            try:
                text = await self._compose(state, emit=None)
            except LlmError:
                return {"qa": report, "escalation": Escalation(reason="TOOL_FAILURE")}
            return {
                "draft": Draft(text=text, attempt=2),
                "qa": report.model_copy(update={"regenerated": True}),
            }
        if not report.passed:
            reason: EscalationReason = (
                "GUARDRAIL" if "card_number" in report.failed_checks else "UNGROUNDED_ANSWER"
            )
            return {"qa": report, "escalation": Escalation(reason=reason)}
        citations = _citations(draft.text, retrieval.chunks)
        return {
            "qa": report,
            "result": TurnResult(outcome="answered", text=draft.text, citations=citations),
            "scenario": scenario.model_copy(update={"status": "done"}),
        }

    # --- Неясные запросы и сбои ---

    @step("clarify")
    async def clarify(self, state: State) -> Any:
        turn, scenario = state["turn"], state["scenario"]
        streak = turn.unclear_streak + 1
        if streak >= MAX_UNCLEAR_ANSWERS:
            return {
                "escalation": Escalation(reason="UNCLEAR_REQUEST"),
                "turn": turn.model_copy(update={"unclear_streak": streak}),
            }
        return {
            "turn": turn.model_copy(update={"unclear_streak": streak}),
            "result": TurnResult(outcome="clarified", text=texts.CLARIFY, kind="question"),
            "scenario": scenario.model_copy(update={"status": "done"}),
        }

    @step("handle_tool_failure", announced=False)
    async def handle_tool_failure(self, state: State) -> Any:
        """Interrupt. Не удался вызов инструмента только
        для чтения; клиент выбирает, что делать дальше."""
        failure = state["failure"]
        question = (
            f"{CUSTOMER_WORDS[failure.error_code]} Повторить попытку, передать обращение "
            "оператору или закрыть запрос?"
        )
        reply = FailureReply.model_validate(
            interrupt(
                {
                    "kind": "failure_choice",
                    "text": question,
                    "options": [option.model_dump() for option in FAILURE_OPTIONS],
                }
            )
        )
        rounds = failure.rounds + 1
        if reply.decision == "escalate" or (
            reply.decision == "retry" and rounds > MAX_FAILURE_ROUNDS
        ):
            return Command(
                goto="escalate",
                update={
                    "escalation": Escalation(reason="TOOL_FAILURE"),
                    "failure": failure.model_copy(update={"rounds": rounds}),
                },
            )
        if reply.decision == "stop":
            return Command(
                goto="finish",
                update={
                    "failure": None,
                    "result": TurnResult(outcome="declined", text=texts.STOPPED),
                    "scenario": state["scenario"].model_copy(update={"status": "cancelled"}),
                },
            )
        return Command(
            goto=FAILURE_ROUTE[failure.tool],
            update={
                "failure": failure.model_copy(update={"rounds": rounds}),
                "result": TurnResult(),
            },
        )

    # --- Завершения ---

    @step("escalation")
    async def escalate(self, state: State) -> Any:
        escalation, session, scenario = state["escalation"], state["session"], state["scenario"]
        conversation_id = UUID(session.conversation_id)
        ticket = await self.rt.store.create_ticket(
            conversation_id,
            scenario_id=session.scenario_id,
            reason=escalation.reason,
            summary=escalation_summary(state),
            transcript=_transcript(state["messages"]),
        )
        number = ticket_number(ticket.id)
        log.warning(
            "escalated",
            reason=escalation.reason,
            intent=scenario.intent,
            stage=scenario.status,
        )
        self._writer()({"type": "escalation", "ticket_id": number, "reason": escalation.reason})
        text = texts.handed_over(number)
        if escalation.reason == "UNGROUNDED_ANSWER":
            text = texts.unsure_answer(number)
        elif escalation.reason == "OUTCOME_UNKNOWN":
            text = f"{texts.outcome_unknown()} Номер обращения: {number}."
        return {
            "escalation": Escalation(reason=escalation.reason, ticket_id=number),
            "result": TurnResult(
                outcome="escalated", text=text, kind="escalation", ticket_id=number
            ),
            "scenario": scenario.model_copy(update={"status": "escalated"}),
        }

    @step("finish")
    async def finish(self, state: State) -> Any:
        result, scenario = state["result"], state["scenario"]
        # Вопрос держит сценарий в ожидании; закрывает его только завершённый ход.
        status = "done" if scenario.status in IN_PROGRESS_STATUSES else scenario.status
        self._writer()(
            {
                "type": "message",
                "text": result.text,
                "kind": result.kind,
                "citations": [citation.model_dump() for citation in result.citations],
                "ticket_id": result.ticket_id,
            }
        )
        return {"scenario": scenario.model_copy(update={"status": status})}

    # --- Вспомогательные функции ---

    def _writer(self) -> Writer:
        return get_stream_writer()

    def _delta_writer(self) -> Callable[[str], None]:
        writer = get_stream_writer()

        def emit(delta: str) -> None:
            writer({"type": "delta", "text": delta})

        return emit

    async def _tool[T](
        self, name: str, call: Callable[..., Awaitable[T]], /, *args: Any, **kwargs: Any
    ) -> ToolOutcome[T]:
        """Вызов инструмента: объявляется в потоке и запоминается для статистики хода.

        Сервис, ответивший «нет», отказал в запросе: на трейсе это не
        сбой. Вызов, который не сработал, оставляет свой спан с ошибкой.

        Чтение вызывается здесь по имени, вместе со своими аргументами: ответ
        сервиса сохраняется вместе с ними — для повторного прогона хода.
        """
        writer = get_stream_writer()
        started = perf_counter()
        answer: ToolError | None = None
        value: T | None = None
        try:
            with self.rt.obs.tool(name) as span:
                try:
                    value = await call(*args, **kwargs)
                except ToolError as error:
                    # На спан, пока тот не закончился: после этого в него ничего не добавить.
                    mark(span, {"tool.error_code": error.code})
                    if error.failed:
                        raise
                    answer = error
        except ToolError as error:
            answer = error
        note_read(name, kwargs, value, answer)
        if answer is not None:
            latency = _ms(started)
            self.rt.obs.tool_finished(
                name, ok=False, error_code=answer.code, refused=not answer.failed
            )
            if answer.failed:
                log.warning("tool.failed", tool=name, error_code=answer.code, latency_ms=latency)
            else:
                log.info("tool.refused", tool=name, error_code=answer.code, latency_ms=latency)
            writer(
                {
                    "type": "tool",
                    "name": name,
                    "status": "error",
                    "error_code": answer.code,
                    "latency_ms": latency,
                }
            )
            record = ToolCall(tool=name, ok=False, latency_ms=latency, error_code=answer.code)
            return ToolOutcome(record, error=answer)
        latency = _ms(started)
        writer({"type": "tool", "name": name, "status": "ok", "latency_ms": latency})
        self.rt.obs.tool_finished(name, ok=True)
        return ToolOutcome(ToolCall(tool=name, ok=True, latency_ms=latency), value=cast(T, value))

    def _read_failed(
        self, state: State, outcome: ToolOutcome[Any], scenario: Scenario, slots: Slots
    ) -> dict[str, Any]:
        assert outcome.error is not None
        error = outcome.error
        results = [outcome.record]
        if error.transient:
            previous = state.get("failure")
            return {
                "tool_results": results,
                "failure": Failure(
                    # Имя, под которым граф знает вызов: по нему уходит повтор.
                    tool=outcome.record.tool,
                    error_code=error.code,
                    detail=error.detail,
                    rounds=previous.rounds if previous else 0,
                ),
                "scenario": scenario.model_copy(update={"status": "waiting_after_failure"}),
            }
        if error.code in ("ORDER_NOT_FOUND", "INVALID_INPUT"):
            # Заказ неизвестен или задан неверно: спросить номер ещё раз.
            return {
                "tool_results": results,
                "failure": None,
                "slots": slots.model_copy(update={"order_id": None}),
                "scenario": scenario.model_copy(update={"status": "slot_filling"}),
                "result": TurnResult(
                    outcome="awaiting_input",
                    text=texts.not_found(slots.order_id or ""),
                    kind="question",
                ),
            }
        return {
            "tool_results": results,
            "failure": None,
            "result": TurnResult(outcome="answered", text=texts.business_failure(error)),
            "scenario": scenario.model_copy(update={"status": "cancelled"}),
        }
