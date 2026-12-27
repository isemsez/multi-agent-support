"""Проводит один ход: новый сценарий или возобновление, правила без модели, поток, запись."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from decimal import Decimal
from time import perf_counter
from typing import Any, Literal, cast
from uuid import UUID, uuid4

import structlog
from langgraph.types import Command, RunnableConfig
from opentelemetry.trace import Span, Status, StatusCode
from structlog.contextvars import bind_contextvars, unbind_contextvars

from app.config import GRAPH_VERSION
from app.guardrails.injection import detect_injection
from app.guardrails.pii import has_card_number, redact
from app.llm.ledger import CallLedger, call_budget
from app.observability import mark, show
from app.observability.observer import current_trace_id
from app.orchestrator import texts
from app.orchestrator.events import Event, EventType, Question
from app.orchestrator.graph import build_graph
from app.orchestrator.nodes import TERMINAL_STATUSES
from app.orchestrator.reads import record_reads
from app.orchestrator.rules import closes, names_operator, wants_human, withdraws
from app.orchestrator.runtime import Runtime
from app.orchestrator.state import (
    Approval,
    Escalation,
    HistoryMessage,
    Outcome,
    Release,
    RouterResult,
    Scenario,
    Session,
    Slots,
    Turn,
    TurnDone,
    TurnFigures,
    TurnInput,
    TurnResult,
    Waiting,
    continued_state,
    new_state,
)
from app.state.models import Conversation
from app.state.repositories import NewMessage, NotFound, TurnRecord

log = structlog.get_logger(__name__)

SCENARIO_ID_LENGTH = 12
#: Чего ход ждёт по типу вопроса.
ASKS: dict[str, Waiting] = {
    "confirmation": "confirmation",
    "human_approval": "operator",
    "failure_choice": "failure_choice",
}


class StaleScenario(Exception):
    """Приостановленный сценарий записан другой версией графа; возобновить его нельзя."""


class Diverged(Exception):
    """Ход нельзя повторить: сценарий этого релиза не там, где стоял живой."""


@dataclass(frozen=True, slots=True)
class Paused:
    """Открытый сценарий. Ждёт ответа на свой вопрос или слота, который может оказаться в тексте."""

    scenario_id: str
    question: Question | None
    #: Что интерфейс показывает о нём: этап, intent, известные к этому моменту слоты.
    status: str
    intent: str | None
    slots: dict[str, Any]


class Orchestrator:
    def __init__(self, runtime: Runtime, checkpointer: Any, *, namespace: str = "") -> None:
        """`namespace` отличает потоки этого оркестратора от потоков живых диалогов: повторный
        прогон держит свои чекпоинты отдельно от тех, с которых возобновляются ходы клиентов."""
        self.rt = runtime
        self._checkpointer = checkpointer
        self.namespace = namespace
        self.graph = build_graph(runtime, checkpointer)

    @staticmethod
    def thread_id(conversation_id: str, scenario_id: str) -> str:
        return f"{conversation_id}:{scenario_id}"

    def thread(self, conversation_id: UUID, scenario_id: str) -> str:
        """Поток сценария, как его знает этот оркестратор."""
        return f"{self.namespace}{self.thread_id(str(conversation_id), scenario_id)}"

    async def drop(self, thread: str) -> None:
        """Забыть поток: всё, что он хранил, исчезает."""
        await self._checkpointer.adelete_thread(thread)

    # --- Что открыто у диалога ---

    async def open_scenario(self, conversation: Conversation) -> Paused | None:
        """Сценарий, который диалог держит открытым;
        если остался завершённый, он закрывается здесь."""
        scenario_id = conversation.current_scenario_id
        if scenario_id is None:
            return None
        paused = await self._open(conversation.id, scenario_id)
        if paused is None:
            await self.rt.store.set_scenario(conversation.id, None)
        return paused

    async def _open(
        self, conversation_id: UUID, scenario_id: str, *, nothing_is_none: bool = False
    ) -> Paused | None:
        """`nothing_is_none`: пустой поток — это сценарий, который
        закончился; повторный прогон так его и понимает. Для живого
        диалога это открытый сценарий без своего чекпоинта, и это ошибка."""
        config = self._config(conversation_id, scenario_id)
        snapshot = await self.graph.aget_state(config)
        values: dict[str, Any] = snapshot.values
        if not values and nothing_is_none:
            return None
        if values.get("graph_version") != GRAPH_VERSION:
            raise StaleScenario(f"scenario {scenario_id} was written by another graph version")
        scenario: Scenario | None = values.get("scenario")
        if scenario is None or scenario.status in TERMINAL_STATUSES:
            await self._close(config, values)
            return None
        slots: Slots | None = values.get("slots")
        known = slots.model_dump() if slots is not None else {}
        for task in snapshot.tasks:
            for pending in task.interrupts:
                if pending.value is not None:
                    question = Question.model_validate(pending.value)
                    return Paused(scenario_id, question, scenario.status, scenario.intent, known)
        return Paused(scenario_id, None, scenario.status, scenario.intent, known)

    async def pending_question(self, conversation: Conversation) -> Question | None:
        """Чего ждёт открытый сценарий; `None`, если он не стоит на вопросе."""
        paused = await self.open_scenario(conversation)
        return paused.question if paused is not None else None

    async def reset(self, conversation: Conversation) -> bool:
        """Закрыть открытый сценарий: его чекпоинты удаляются, ожидающее одобрение отзывается."""
        scenario_id = conversation.current_scenario_id
        if scenario_id is None:
            return False
        config = self._config(conversation.id, scenario_id)
        snapshot = await self.graph.aget_state(config)
        await self._close(config, snapshot.values)
        await self.rt.store.set_scenario(conversation.id, None)
        return True

    # --- Ходы ---

    async def run(
        self,
        conversation: Conversation,
        text: str,
        *,
        release: Release,
        fresh: bool = False,
    ) -> AsyncIterator[Event]:
        """Одно сообщение клиента: новый сценарий, его следующий ход или ответ на его вопрос.

        `fresh` не включает прежнюю историю в контекст — как после долгого молчания.
        """
        turn = self._turn(conversation, text)
        session = Session(
            conversation_id=str(conversation.id),
            scenario_id="",
            user_id=conversation.user_id,
            locale=conversation.locale,
            channel=conversation.channel,
        )
        kept = turn.kept()
        try:
            paused = await self.open_scenario(conversation)
        except StaleScenario:
            await self.reset(conversation)
            await self._record(
                conversation,
                scenario_id=uuid4().hex[:SCENARIO_ID_LENGTH],
                turn=turn,
                release=release,
                outcome="declined",
                messages=[
                    NewMessage("user", turn.redacted_text),
                    NewMessage("assistant", texts.START_OVER),
                ],
                closed=True,
            )
            yield Event("message", {"text": texts.START_OVER, "kind": "answer", "citations": []})
            yield Event("done", {"outcome": "declined", "scenario_closed": True})
            return

        graph_input: Any
        # Что входит в граф, хранится в том виде, в каком решено:
        # кто узнает о завершённом ходе, сможет провести его снова.
        live: TurnInput
        if paused is None:
            scenario_id = uuid4().hex[:SCENARIO_ID_LENGTH]
            session = session.model_copy(update={"scenario_id": scenario_id})
            history = [] if fresh else await self.rt.store.history(conversation.id)
            graph_input = new_state(session, release, turn, history)
            live = TurnInput(kind="new", session=session, turn=kept, history=history)
        else:
            scenario_id = paused.scenario_id
            session = session.model_copy(update={"scenario_id": scenario_id})
            if paused.question is None:
                # Сценарий остановился, чтобы спросить слот;
                # ход продолжается в его собственном потоке.
                graph_input = continued_state(session, release, turn)
                live = TurnInput(kind="slot", session=session, turn=kept)
            else:
                if has_card_number(text):
                    # В приостановленный сценарий ничего не
                    # входит; бот спрашивает ещё раз и ждёт дальше.
                    await self._record(
                        conversation,
                        scenario_id=scenario_id,
                        turn=turn,
                        release=release,
                        outcome="blocked",
                        messages=[NewMessage("assistant", texts.CARD_WARNING, kind="fallback")],
                        closed=False,
                    )
                    yield Event(
                        "message", {"text": texts.CARD_WARNING, "kind": "fallback", "citations": []}
                    )
                    yield Event("done", {"outcome": "blocked", "scenario_closed": False})
                    return
                reply = await self._reply(paused.question, text)
                graph_input = Command(
                    resume=reply,
                    update={
                        "turn": turn,
                        # Вариант в его нынешнем виде, чтобы откат доставал и приостановленные ходы.
                        "release": release,
                        "messages": [HistoryMessage(role="user", content=turn.redacted_text)],
                        "result": TurnResult(),
                    },
                )
                live = TurnInput(
                    kind="answer",
                    session=session,
                    turn=kept,
                    reply={**reply, "text": turn.redacted_text},
                )
        config = self._config(conversation.id, scenario_id)
        async for event in self._drive(
            conversation,
            graph_input,
            config,
            turn,
            scenario_id,
            release,
            live=live,
            from_customer=True,
        ):
            yield event

    async def replay(self, done: TurnDone, *, release: Release) -> AsyncIterator[Event]:
        """Ход клиента, который уже выполнен, проводится снова так, как его вёл бы другой релиз.

        То же сообщение с тем же предшествующим диалогом, в потоках этого оркестратора. Повторный
        прогон продолжается только там, где сценарий этого релиза ждёт так же, как ждал живой.
        После первого различия диалоги больше не совпадают, и `Diverged` об этом сообщает.
        """
        if not self.rt.tools.dry_run or self.rt.store.keeps_writes:
            raise RuntimeError("a replay needs tools in dry run and a store that keeps nothing")
        live = done.input
        session, turn = live.session, live.turn
        conversation_id = UUID(session.conversation_id)
        scenario_id = session.scenario_id
        if live.kind == "new":
            graph_input: Any = new_state(session, release, turn, live.history)
        else:
            paused = await self._open(conversation_id, scenario_id, nothing_is_none=True)
            if paused is None:
                raise Diverged("the scenario is closed here")
            if (live.kind == "slot") != (paused.question is None):
                raise Diverged(
                    "the scenario here waits for an answer to its question"
                    if live.kind == "slot"
                    else "the scenario here waits for no answer"
                )
            if paused.question is None:
                graph_input = continued_state(session, release, turn)
            else:
                graph_input = Command(
                    resume=await self._reply(paused.question, turn.text),
                    update={
                        "turn": turn,
                        "release": release,
                        "messages": [HistoryMessage(role="user", content=turn.redacted_text)],
                        "result": TurnResult(),
                    },
                )
        # Диалог так, каким его видел ход: строка, которую
        # никогда не загружали и никогда не сохранят.
        conversation = Conversation(
            id=conversation_id,
            user_id=session.user_id,
            locale=session.locale,
            channel=session.channel,
            current_scenario_id=scenario_id,
        )
        config = self._config(conversation_id, scenario_id)
        async for event in self._drive(
            conversation,
            graph_input,
            config,
            turn,
            scenario_id,
            release,
            live=None,
            from_customer=True,
        ):
            yield event

    async def decide(
        self,
        conversation: Conversation,
        approval_id: UUID,
        decision: Literal["approved", "rejected"],
        *,
        by: str,
        note: str | None,
        release: Release,
    ) -> AsyncIterator[Event]:
        """Продолжить сценарий, который остановился на одобрении оператора, передав его решение."""
        approval = await self.rt.store.approval(approval_id)
        if approval is None:
            raise NotFound(f"approval {approval_id} does not exist")
        turn = self._turn(conversation, "")
        graph_input: Any = Command(
            resume={"decision": decision, "by": by, "note": note, "text": ""},
            update={"turn": turn, "release": release, "result": TurnResult()},
        )
        config = self._config(conversation.id, approval.scenario_id)
        async for event in self._drive(
            conversation,
            graph_input,
            config,
            turn,
            approval.scenario_id,
            release,
            live=None,
            from_customer=False,
        ):
            yield event

    # --- Внутренности ---

    async def _drive(
        self,
        conversation: Conversation,
        graph_input: Any,
        config: RunnableConfig,
        turn: Turn,
        scenario_id: str,
        release: Release,
        *,
        live: TurnInput | None,
        from_customer: bool,
    ) -> AsyncIterator[Event]:
        """Один проход графа как трейс и контекст лога; работу делает `_pass`."""
        conversation_id = str(conversation.id)
        bind_contextvars(conversation_id=conversation_id, turn=turn.number, scenario_id=scenario_id)
        try:
            with (
                # Каждый вызов модели, из какого бы клиента
                # он ни пришёл, становится спаном этого хода.
                call_budget(
                    self.rt.settings.limits.max_llm_calls_per_turn, on_call=self.rt.obs.llm
                ) as ledger,
                self.rt.obs.turn(
                    text=turn.redacted_text,
                    conversation_id=conversation_id,
                    turn=turn.number,
                    variant=release.variant,
                ) as span,
            ):
                # Строки хода называют его трейс, что бы их ни переносило.
                bind_contextvars(trace_id=current_trace_id())
                async for event in self._pass(
                    conversation,
                    graph_input,
                    config,
                    turn,
                    scenario_id,
                    release,
                    live,
                    ledger,
                    span,
                    from_customer=from_customer,
                ):
                    yield event
        finally:
            unbind_contextvars("conversation_id", "turn", "scenario_id", "trace_id")

    async def _pass(
        self,
        conversation: Conversation,
        graph_input: Any,
        config: RunnableConfig,
        turn: Turn,
        scenario_id: str,
        release: Release,
        live: TurnInput | None,
        ledger: CallLedger,
        span: Span | None,
        *,
        from_customer: bool,
    ) -> AsyncIterator[Event]:
        """Сам проход: поток, запись хода, его счётчики."""
        started = perf_counter()
        first_visible: float | None = None
        question: Question | None = None
        failed = False
        tool_errors = 0
        # Что сервисы ответили на чтения хода — для того, кто проведёт его снова.
        with record_reads() as reads:
            try:
                async for mode, chunk in self.graph.astream(
                    graph_input, config, stream_mode=["custom", "updates"]
                ):
                    if mode == "custom":
                        # Что узел записал в поток, в том виде, как записал: тип и его поля.
                        data = dict(cast(dict[str, Any], chunk))
                        kind = cast(EventType, data.pop("type"))
                        if kind == "tool" and data["status"] == "error":
                            tool_errors += 1
                        if kind in ("delta", "message") and first_visible is None:
                            first_visible = perf_counter()
                        yield Event(kind, data)
                    elif isinstance(chunk, dict) and "__interrupt__" in chunk:
                        for pending in chunk["__interrupt__"]:
                            if pending.value is not None:
                                question = Question.model_validate(pending.value)
                                yield Event("question", question.model_dump())
            except AssertionError:
                # Незапланированный вызов модели в тесте должен уронить тест, а не оборвать диалог.
                raise
            except Exception:
                # Диалог должен пережить всё, что узел может бросить.
                failed = True
                log.exception("turn.failed")
        if live is not None:
            live.reads = reads
        snapshot = await self.graph.aget_state(config)
        state: dict[str, Any] = snapshot.values
        scenario: Scenario = state.get("scenario") or Scenario(status="cancelled")
        waiting: Waiting | None = None
        if failed:
            result = TurnResult(outcome="fallback", text=texts.TURN_FAILED, kind="fallback")
            yield Event("error", {"code": "turn_failed", "message": texts.TURN_FAILED})
            yield Event("message", {"text": texts.TURN_FAILED, "kind": "fallback", "citations": []})
        else:
            result = state.get("result") or TurnResult()
            if question is not None:
                # Ход заканчивается вопросом; его текст — запись того, что показали.
                outcome: Outcome = (
                    "fallback" if question.kind == "failure_choice" else "awaiting_input"
                )
                result = TurnResult(outcome=outcome, text=question.text, kind="question")
                waiting = ASKS[question.kind]
                if first_visible is None:
                    first_visible = perf_counter()
            elif result.outcome == "awaiting_input":
                # Не хватает слота: ход заканчивается вопросом о нём.
                waiting = "slot"
        closed = failed or scenario.status in TERMINAL_STATUSES
        messages: list[NewMessage] = []
        if from_customer and not failed:
            messages.append(NewMessage("user", turn.redacted_text))
        if result.text:
            meta: dict[str, Any] = {"citations": [c.model_dump() for c in result.citations]}
            if result.ticket_id:
                meta["ticket_id"] = result.ticket_id
            messages.append(NewMessage("assistant", result.text, kind=result.kind, meta=meta))

        router: RouterResult | None = state.get("router")
        escalation: Escalation | None = state.get("escalation")
        # Серия неясных растёт, только пока запрос остаётся нераспознанным.
        unclear = state["turn"].unclear_streak if scenario.intent == "other" else 0
        record = TurnRecord(
            conversation_id=conversation.id,
            scenario_id=scenario_id,
            turn_no=turn.number,
            variant=release.variant,
            outcome=result.outcome,
            latency_ms=_ms(perf_counter() - started),
            messages=messages,
            # intent сценария: ответ на вопрос о слоте принадлежит его запросу.
            intent=(scenario.intent or router.intent) if router else None,
            escalation_reason=(
                escalation.reason
                if result.outcome == "escalated" and escalation is not None
                else None
            ),
            ttfb_ms=_ms(first_visible - started) if first_visible is not None else None,
            qa_mode=release.qa_mode,
            llm_calls=len(ledger.records),
            tokens_in=ledger.usage.prompt_tokens,
            tokens_out=ledger.usage.completion_tokens,
            cost_usd=Decimal(str(round(ledger.cost_usd, 8))),
            tool_errors=tool_errors,
            models=sorted({call.model for call in ledger.records}),
            prompts=sorted({call.prompt_id for call in ledger.records if call.prompt_id}),
            unclear_count=unclear,
            scenario_closed=closed,
            now=turn.at,
        )
        await self.rt.store.record_turn(record)
        if closed:
            await self._close(config, state)
        figures = TurnFigures.model_validate(
            {
                "outcome": result.outcome,
                "intent": record.intent,
                "escalation_reason": record.escalation_reason,
                "waiting": waiting,
                "latency_ms": record.latency_ms,
                "ttfb_ms": record.ttfb_ms,
                "cost_usd": float(record.cost_usd),
                "llm_calls": record.llm_calls,
            }
        )
        if live is not None:
            await self.rt.report(TurnDone(input=live, release=release, figures=figures))
        self.rt.obs.turn_finished(
            intent=record.intent,
            outcome=record.outcome,
            variant=record.variant,
            qa_mode=record.qa_mode,
            latency_ms=record.latency_ms,
            first_visible_ms=record.ttfb_ms,
            escalation_reason=record.escalation_reason,
            cost_usd=float(record.cost_usd),
        )
        # Ответ и итог хода; неудавшийся ход говорит об этом на своём спане.
        show(span, text=result.text, output=True)
        mark(
            span,
            {
                "turn.intent": record.intent,
                "turn.outcome": record.outcome,
                "turn.escalation_reason": record.escalation_reason,
                "turn.qa_mode": record.qa_mode,
                "turn.scenario_closed": closed,
                "turn.llm_calls": record.llm_calls,
                "turn.tokens_in": record.tokens_in,
                "turn.tokens_out": record.tokens_out,
                "turn.cost_usd": float(record.cost_usd),
                "turn.tool_errors": tool_errors,
                "turn.error": "turn_failed" if failed else None,
            },
        )
        if failed and span is not None:
            span.set_status(Status(StatusCode.ERROR, "turn_failed"))
        log.info(
            "turn.finished",
            outcome=record.outcome,
            intent=record.intent,
            escalation_reason=record.escalation_reason,
            latency_ms=record.latency_ms,
            ttfb_ms=record.ttfb_ms,
            llm_calls=record.llm_calls,
            cost_usd=float(record.cost_usd),
        )
        yield Event(
            "done",
            {
                "outcome": result.outcome,
                "intent": record.intent,
                "escalation_reason": record.escalation_reason,
                "waiting": waiting,
                "variant": release.variant,
                "latency_ms": record.latency_ms,
                "ttfb_ms": record.ttfb_ms,
                "cost_usd": float(record.cost_usd),
                "llm_calls": record.llm_calls,
                "scenario_closed": closed,
                "ticket_id": result.ticket_id,
            },
        )

    async def _reply(self, question: Question, text: str) -> dict[str, Any]:
        """Что слышит приостановленный узел. Правила без модели решают раньше, чем его спросят."""
        human, withdrawal = wants_human(text), withdraws(text)
        if question.kind == "confirmation":
            return {
                "decision": "escalate" if human else "decline" if withdrawal else None,
                "text": text,
            }
        if question.kind == "failure_choice":
            # Три пути, которые предложил вопрос, распознаются по
            # их словам в любой форме; всё остальное просит повтор.
            way = (
                "escalate"
                if human
                else "stop"
                if withdrawal or closes(text)
                else "escalate"
                if names_operator(text)
                else "retry"
            )
            return {"decision": way, "text": text}
        decision = "escalate" if human else "decline" if withdrawal else "user_message"
        if decision == "user_message" and question.approval_id:
            approval = await self.rt.store.approval(UUID(question.approval_id))
            now = self.rt.now()
            if approval is None or approval.status != "pending" or approval.expires_at <= now:
                decision = "expired"
        return {"decision": decision, "text": text}

    async def _close(self, config: RunnableConfig, state: dict[str, Any]) -> None:
        approval: Approval | None = state.get("approval")
        if approval and approval.approval_id and approval.status == "pending":
            await self.rt.store.revoke_approval(UUID(approval.approval_id), "scenario closed")
        await self._checkpointer.adelete_thread(thread_id_of(config))

    def _turn(self, conversation: Conversation, text: str) -> Turn:
        redacted = redact(text)
        return Turn(
            number=(conversation.turn_count or 0) + 1,
            text=text,
            redacted_text=redacted.text,
            at=self.rt.now(),
            unclear_streak=conversation.unclear_count or 0,
            injection=list(detect_injection(text)),
        )

    def _config(self, conversation_id: UUID, scenario_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": self.thread(conversation_id, scenario_id)}}

    async def _record(
        self,
        conversation: Conversation,
        *,
        scenario_id: str,
        turn: Turn,
        release: Release,
        outcome: str,
        messages: list[NewMessage],
        closed: bool,
    ) -> None:
        """Ход, который так и не вошёл в граф: ничего не потрачено и ничего не направлено."""
        await self.rt.store.record_turn(
            TurnRecord(
                conversation_id=conversation.id,
                scenario_id=scenario_id,
                turn_no=turn.number,
                variant=release.variant,
                outcome=outcome,
                latency_ms=0,
                messages=messages,
                unclear_count=0 if outcome != "blocked" else turn.unclear_streak,
                scenario_closed=closed,
                now=turn.at,
            )
        )


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def thread_id_of(config: RunnableConfig) -> str:
    return str(config["configurable"]["thread_id"])
