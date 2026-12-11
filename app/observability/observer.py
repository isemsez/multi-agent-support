"""What the orchestrator reports while it works: spans for Phoenix, counters for Prometheus.

One instance serves the whole process. Code that has none, as in tests, gets `OFF`: it answers
every call and does nothing.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

from langgraph.errors import GraphInterrupt
from openinference.semconv import trace as semconv
from opentelemetry import trace as otel_trace

from app.llm.types import LlmCallRecord
from app.observability.metrics import Metrics
from app.observability.tracing import INPUT, LLM_TEXT_LIMIT, Tracing

ATTR = semconv.SpanAttributes
Kinds = semconv.OpenInferenceSpanKindValues

#: The steps that stand between the customer and the model or the services, by node name.
GUARDRAIL_STEPS = frozenset({"intake", "qa_gate"})


@dataclass(frozen=True)
class Observability:
    tracing: Tracing
    metrics: Metrics
    #: False for a shadow replay. Its model calls are traced and paid for like any other, but
    #: no turn and no tool call of it counts as one the service lived through.
    live: bool = True

    def start(self) -> None:
        self.tracing.start()

    async def stop(self) -> None:
        await self.tracing.stop()

    # --- Spans ---

    def turn(
        self, *, text: str, conversation_id: str, turn: int, variant: str
    ) -> AbstractContextManager[Any]:
        """The trace of one turn: everything the turn does hangs under this span."""
        return self.tracing.span(
            "turn",
            kind=Kinds.AGENT.value,
            attributes={
                INPUT: text,
                "conversation.id": conversation_id,
                "turn.number": turn,
                "release.variant": variant,
            },
        )

    def node(self, name: str, *, step: str | None = None) -> AbstractContextManager[Any]:
        """A span named after the node of the graph; `step` is the label the stream shows for it."""
        return self.tracing.span(
            f"node.{name}",
            kind=Kinds.GUARDRAIL.value if name in GUARDRAIL_STEPS else Kinds.CHAIN.value,
            attributes={"node.name": name, "node.step": step},
            pause=GraphInterrupt,
        )

    def tool(self, name: str) -> AbstractContextManager[Any]:
        return self.tracing.span(
            f"tool.{name}", kind=Kinds.TOOL.value, attributes={ATTR.TOOL_NAME: name}
        )

    def llm(self, record: LlmCallRecord) -> None:
        """A model call, told about once it is over: its span and its tokens."""
        self.tracing.finished(
            f"llm.{record.role}",
            kind=Kinds.LLM.value,
            attributes={
                ATTR.LLM_MODEL_NAME: record.model,
                ATTR.LLM_PROVIDER: record.provider,
                "llm.role": record.role,
                "llm.prompt_id": record.prompt_id,
                "llm.streamed": record.streamed,
                ATTR.LLM_TOKEN_COUNT_PROMPT: record.usage.prompt_tokens,
                ATTR.LLM_TOKEN_COUNT_COMPLETION: record.usage.completion_tokens,
                ATTR.LLM_TOKEN_COUNT_TOTAL: (
                    record.usage.prompt_tokens + record.usage.completion_tokens
                ),
                ATTR.LLM_COST_TOTAL: record.cost_usd,
            },
            duration_ms=record.latency_ms,
            error=record.error,
            # The latest part of a long prompt is the part that matters: the question comes last.
            text=record.input_text[-LLM_TEXT_LIMIT:],
            output=record.output_text[:LLM_TEXT_LIMIT],
        )
        self.metrics.llm(
            model=record.model,
            role=record.role,
            prompt_tokens=record.usage.prompt_tokens,
            completion_tokens=record.usage.completion_tokens,
            cost_usd=record.cost_usd,
        )

    # --- Counters ---

    def turn_finished(
        self,
        *,
        intent: str | None,
        outcome: str,
        variant: str,
        qa_mode: str | None,
        latency_ms: int,
        first_visible_ms: int | None,
        escalation_reason: str | None = None,
        cost_usd: float = 0.0,
    ) -> None:
        if self.live:
            self.metrics.turn(
                intent=intent,
                outcome=outcome,
                variant=variant,
                qa_mode=qa_mode,
                latency_ms=latency_ms,
                first_visible_ms=first_visible_ms,
                escalation_reason=escalation_reason,
                cost_usd=cost_usd,
            )

    def tool_finished(
        self, name: str, *, ok: bool, error_code: str | None = None, refused: bool = False
    ) -> None:
        if self.live:
            self.metrics.tool(name, ok=ok, error_code=error_code, refused=refused)

    def shadow(self, dimension: str) -> None:
        self.metrics.shadow(dimension)


#: Answers everything, records nothing: what code sees when nothing was wired up.
OFF = Observability(Tracing(None), Metrics())


def current_trace_id() -> str | None:
    """The trace the current code runs in, if any: logs carry it next to the spans."""
    context = otel_trace.get_current_span().get_span_context()
    if not context.is_valid:
        return None
    return otel_trace.format_trace_id(context.trace_id)
