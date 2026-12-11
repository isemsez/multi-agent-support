"""Runs one turn: new scenario or resume, the rules that need no model, the stream, the record."""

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
#: What the kind of a question says the turn waits for.
ASKS: dict[str, Waiting] = {
    "confirmation": "confirmation",
    "human_approval": "operator",
    "failure_choice": "failure_choice",
}


class StaleScenario(Exception):
    """The paused scenario was written by another version of the graph; it cannot be resumed."""


class Diverged(Exception):
    """A turn cannot be replayed: the scenario of this release is not where the live one was."""


@dataclass(frozen=True, slots=True)
class Paused:
    """An open scenario. It waits for an answer to its question, or for a slot the text may hold."""

    scenario_id: str
    question: Question | None
    #: What the interface shows of it: the stage, the intent, the slots known so far.
    status: str
    intent: str | None
    slots: dict[str, Any]


class Orchestrator:
    def __init__(self, runtime: Runtime, checkpointer: Any, *, namespace: str = "") -> None:
        """`namespace` tells the threads of this orchestrator from those of the live dialogues:
        a replay keeps its checkpoints apart from the ones the customers' turns are resumed from."""
        self.rt = runtime
        self._checkpointer = checkpointer
        self.namespace = namespace
        self.graph = build_graph(runtime, checkpointer)

    @staticmethod
    def thread_id(conversation_id: str, scenario_id: str) -> str:
        return f"{conversation_id}:{scenario_id}"

    def thread(self, conversation_id: UUID, scenario_id: str) -> str:
        """The thread of a scenario as this orchestrator knows it."""
        return f"{self.namespace}{self.thread_id(str(conversation_id), scenario_id)}"

    async def drop(self, thread: str) -> None:
        """Forget a thread: what it held is gone."""
        await self._checkpointer.adelete_thread(thread)

    # --- What a conversation has open ---

    async def open_scenario(self, conversation: Conversation) -> Paused | None:
        """The scenario the conversation has open; a finished leftover is closed here."""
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
        """`nothing_is_none`: a thread that holds nothing is a scenario that is over, which is
        what it means for a replay. For a live conversation it is an open scenario without its
        checkpoint, and that is an error."""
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
        """What the open scenario waits for; `None` when it is not paused on a question."""
        paused = await self.open_scenario(conversation)
        return paused.question if paused is not None else None

    async def reset(self, conversation: Conversation) -> bool:
        """Close the open scenario: its checkpoints go, a pending approval is withdrawn."""
        scenario_id = conversation.current_scenario_id
        if scenario_id is None:
            return False
        config = self._config(conversation.id, scenario_id)
        snapshot = await self.graph.aget_state(config)
        await self._close(config, snapshot.values)
        await self.rt.store.set_scenario(conversation.id, None)
        return True

    # --- Turns ---

    async def run(
        self,
        conversation: Conversation,
        text: str,
        *,
        release: Release,
        fresh: bool = False,
    ) -> AsyncIterator[Event]:
        """One customer message: a new scenario, its next turn, or an answer to its question.

        `fresh` leaves the earlier history out of the context, as after a long silence.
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
        # What goes into the graph, kept as it is decided: whoever hears of the finished turn
        # can run it again.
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
                # The scenario stopped to ask for a slot; the turn goes on in its own thread.
                graph_input = continued_state(session, release, turn)
                live = TurnInput(kind="slot", session=session, turn=kept)
            else:
                if has_card_number(text):
                    # Nothing enters the paused scenario; the bot asks again and keeps waiting.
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
                        # The variant as it is now, so that a rollback reaches paused turns too.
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
        """A customer turn that has run, run again as another release would handle it.

        The same message with the same dialogue before it, in the threads of this orchestrator.
        It goes on only where the scenario of this release waits as the live one did: after the
        first difference the two are no longer the same dialogue, and `Diverged` says so.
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
        # The conversation as the turn saw it: a row that was never loaded and is never saved.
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
        """Continue a scenario paused at an operator approval with the operator's decision."""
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

    # --- Internals ---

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
        """One pass of the graph as a trace and a log context; `_pass` does the work."""
        conversation_id = str(conversation.id)
        bind_contextvars(conversation_id=conversation_id, turn=turn.number, scenario_id=scenario_id)
        try:
            with (
                # Every model call, by whichever client, ends up as a span of this turn.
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
                # The lines of the turn name its trace, whatever carries them.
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
        """The pass itself: the stream, the record of the turn, its counters."""
        started = perf_counter()
        first_visible: float | None = None
        question: Question | None = None
        failed = False
        tool_errors = 0
        # What the services answered the reads of the turn, for whoever runs it again.
        with record_reads() as reads:
            try:
                async for mode, chunk in self.graph.astream(
                    graph_input, config, stream_mode=["custom", "updates"]
                ):
                    if mode == "custom":
                        # What a node wrote to the stream, as it wrote it: a type and its fields.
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
                # An unscripted model call in a test must fail that test, not end the dialogue.
                raise
            except Exception:
                # The dialogue must survive anything a node can throw.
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
                # The turn ends with a question; its text is the record of what was shown.
                outcome: Outcome = (
                    "fallback" if question.kind == "failure_choice" else "awaiting_input"
                )
                result = TurnResult(outcome=outcome, text=question.text, kind="question")
                waiting = ASKS[question.kind]
                if first_visible is None:
                    first_visible = perf_counter()
            elif result.outcome == "awaiting_input":
                # A slot is missing: the turn ends with the question about it.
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
        # The unclear streak only grows while the request stays unrecognised.
        unclear = state["turn"].unclear_streak if scenario.intent == "other" else 0
        record = TurnRecord(
            conversation_id=conversation.id,
            scenario_id=scenario_id,
            turn_no=turn.number,
            variant=release.variant,
            outcome=result.outcome,
            latency_ms=_ms(perf_counter() - started),
            messages=messages,
            # The scenario's intent: an answer to a slot question belongs to its request.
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
        # The answer and what the turn came to; a turn that failed says so on its span.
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
        """What the paused node hears. The rules without a model decide before it is asked."""
        human, withdrawal = wants_human(text), withdraws(text)
        if question.kind == "confirmation":
            return {
                "decision": "escalate" if human else "decline" if withdrawal else None,
                "text": text,
            }
        if question.kind == "failure_choice":
            # The three ways the question offered, by their words in whatever form they come;
            # anything else asks for the repeat.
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
        """A turn that never entered the graph: nothing was spent and nothing was routed."""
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
