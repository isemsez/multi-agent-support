"""Что оркестратор сообщает во время работы: спаны для Phoenix, счётчики для Prometheus.

Один экземпляр обслуживает весь процесс. Код без своего экземпляра, как
в тестах, получает `OFF`: тот отвечает на любой вызов и ничего не делает.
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

#: Шаги, которые стоят между клиентом и моделью или сервисами, по имени узла.
GUARDRAIL_STEPS = frozenset({"intake", "qa_gate"})


@dataclass(frozen=True)
class Observability:
    tracing: Tracing
    metrics: Metrics
    #: False для повторного прогона тени. Его вызовы модели попадают в трейсы и оплачиваются,
    #: как любые другие. Но ни его ходы, ни вызовы инструментов не идут в счёт как живые.
    live: bool = True

    def start(self) -> None:
        self.tracing.start()

    async def stop(self) -> None:
        await self.tracing.stop()

    # --- Спаны ---

    def turn(
        self, *, text: str, conversation_id: str, turn: int, variant: str
    ) -> AbstractContextManager[Any]:
        """Трейс одного хода: всё, что делает ход, висит под этим спаном."""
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
        """Спан, названный по узлу графа; `step` —
        метка, которую поток событий показывает для него."""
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
        """Вызов модели, о котором сообщают, когда он закончился: его спан и его токены."""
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
            # Последняя часть длинного промпта — та, что важна: вопрос приходит последним.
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

    # --- Счётчики ---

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


#: Отвечает на всё, ничего не записывает: то, что видит код, когда ничего не подключено.
OFF = Observability(Tracing(None), Metrics())


def current_trace_id() -> str | None:
    """Трейс, в котором работает текущий код, если он есть: логи несут его рядом со спанами."""
    context = otel_trace.get_current_span().get_span_context()
    if not context.is_valid:
        return None
    return otel_trace.format_trace_id(context.trace_id)
