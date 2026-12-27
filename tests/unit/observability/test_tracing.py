"""Один трейс на ход: спан для каждого узла, каждого
вызова модели, каждого вызова инструмента; ничего личного."""

from __future__ import annotations

import pytest
from langgraph.errors import GraphInterrupt
from langgraph.types import Interrupt
from opentelemetry.trace import StatusCode
from prometheus_client import generate_latest

from app.config import Settings
from app.llm.types import LlmCallRecord, Usage
from app.observability import mark, show
from app.observability.tracing import INPUT, KIND, OUTPUT, Kinds, Tracing
from tests.helpers import Recorder

ROUTER_CALL = LlmCallRecord(
    role="router",
    model="deepseek-flash",
    provider="deepseek",
    prompt_id="router.v3",
    usage=Usage(prompt_tokens=120, completion_tokens=30),
    cost_usd=0.001,
    latency_ms=240,
    input_text="system: ты — маршрутизатор\nuser: Где мой заказ?",
    output_text='{"intent": "order_status", "confidence": 0.95}',
)


async def test_a_turn_is_one_trace_with_a_span_for_each_node_model_call_and_tool_call() -> None:
    recorder = Recorder.start()
    obs = recorder.obs
    try:
        with obs.turn(
            text="Где мой заказ ORD-1001?", conversation_id="c-1", turn=1, variant="stable"
        ) as turn_span:
            with obs.node("intake"):
                pass
            with obs.node("classify"):
                obs.llm(ROUTER_CALL)
            with obs.tool("get_order"):
                pass
            show(turn_span, text="Заказ ORD-1001 в доставке.", output=True)
            mark(turn_span, {"turn.outcome": "answered"})
    finally:
        await recorder.stop()

    # Спаны приходят по мере завершения; каждый лист — раньше
    # спана, в котором он работал, а сам ход — последним.
    assert recorder.paths() == [
        "turn>node.intake",
        "turn>node.classify>llm.router",
        "turn>node.classify",
        "turn>tool.get_order",
        "turn",
    ]

    turn = recorder.span("turn")
    assert turn.attributes[KIND] == Kinds.AGENT.value
    assert turn.attributes[INPUT] == "Где мой заказ ORD-1001?"
    assert turn.attributes[OUTPUT] == "Заказ ORD-1001 в доставке."
    assert turn.attributes["turn.number"] == 1
    assert turn.attributes["turn.outcome"] == "answered"

    call = recorder.span("llm.router")
    assert call.attributes[KIND] == Kinds.LLM.value
    assert call.attributes["llm.model_name"] == "deepseek-flash"
    assert call.attributes["llm.prompt_id"] == "router.v3"
    assert call.attributes["llm.token_count.prompt"] == 120
    assert call.attributes["llm.token_count.total"] == 150
    assert call.attributes["llm.cost.total"] == pytest.approx(0.001)
    assert call.attributes[INPUT] == ROUTER_CALL.input_text
    assert call.attributes[OUTPUT] == ROUTER_CALL.output_text

    tool = recorder.span("tool.get_order")
    assert tool.attributes[KIND] == Kinds.TOOL.value
    assert tool.attributes["tool.name"] == "get_order"

    # Счётчики двигаются вместе со спанами.
    assert 'support_llm_tokens_total{direction="prompt",model="deepseek-flash"} 120.0' in (
        generate_latest(obs.metrics.registry).decode()
    )


async def test_guardrail_steps_are_told_apart_from_the_others() -> None:
    recorder = Recorder.start()
    try:
        for name in ("intake", "qa_gate", "classify"):
            with recorder.obs.node(name):
                pass
        kinds = {
            span.name: span.attributes[KIND] for span in recorder.exporter.get_finished_spans()
        }
    finally:
        await recorder.stop()

    assert kinds == {
        "node.intake": Kinds.GUARDRAIL.value,
        "node.qa_gate": Kinds.GUARDRAIL.value,
        "node.classify": Kinds.CHAIN.value,
    }


async def test_personal_data_is_masked_before_it_reaches_a_span() -> None:
    recorder = Recorder.start()
    try:
        with recorder.obs.turn(
            text="Мой телефон +7 912 345-67-89", conversation_id="c-1", turn=1, variant="stable"
        ) as span:
            show(span, text="Письмо на anya@example.com", output=True)
            mark(span, {"customer.card": "4111 1111 1111 1111"})
    finally:
        await recorder.stop()

    turn = recorder.span("turn")
    assert turn.attributes[INPUT] == "Мой телефон [PHONE]"
    assert turn.attributes[OUTPUT] == "Письмо на [EMAIL]"
    assert turn.attributes["customer.card"] == "[CARD]"


async def test_a_failure_leaves_its_type_and_a_masked_trace_of_its_frames() -> None:
    recorder = Recorder.start()
    try:
        with pytest.raises(ValueError), recorder.obs.node("classify"):
            raise ValueError("телефон +7 912 345-67-89")
    finally:
        await recorder.stop()

    span = recorder.span("node.classify")
    assert span.status.status_code == StatusCode.ERROR
    assert span.status.description == "ValueError"
    event = span.events[0]
    assert event.name == "exception"
    details = dict(event.attributes or {})
    assert details["exception.type"] == "ValueError"
    assert "ValueError: телефон [PHONE]" in str(details["exception.stacktrace"])


async def test_a_node_pausing_for_an_answer_is_not_a_failure() -> None:
    recorder = Recorder.start()
    try:
        with pytest.raises(GraphInterrupt), recorder.obs.node("request_confirmation"):
            # Что возбуждает `interrupt`, когда узел спрашивает клиента о чём-то.
            raise GraphInterrupt(Interrupt(value={"kind": "confirmation"}))
    finally:
        await recorder.stop()

    span = recorder.span("node.request_confirmation")
    assert span.attributes["paused"] is True
    assert span.status.status_code == StatusCode.UNSET
    assert not span.events


async def test_a_failed_model_call_is_marked_with_what_went_wrong() -> None:
    recorder = Recorder.start()
    obs = recorder.obs
    try:
        obs.llm(
            LlmCallRecord(
                role="answer",
                model="deepseek-v4-pro",
                provider="deepseek",
                prompt_id=None,
                usage=Usage(),
                cost_usd=0.0,
                latency_ms=30000,
                error="LlmUnavailableError: request timed out",
            )
        )
    finally:
        await recorder.stop()

    call = recorder.span("llm.answer")
    assert call.status.status_code == StatusCode.ERROR
    assert call.status.description == "LlmUnavailableError: request timed out"
    assert INPUT not in call.attributes


async def test_tracing_off_records_nothing_and_asks_for_nothing() -> None:
    tracing = Tracing(Settings(_env_file=None, tracing_enabled=False))
    tracing.start()

    assert not tracing.enabled
    with tracing.span("turn") as span:
        assert span is None
        show(span, text="text")
        mark(span, {"a": 1})
    assert tracing.finished("llm.router", kind="LLM", attributes={}, duration_ms=5) is None


async def test_tracing_follows_the_switch_in_the_settings() -> None:
    # Порт, на котором никто не слушает: спан не создаётся, поэтому туда никогда ничего не уходит.
    tracing = Tracing(
        Settings(_env_file=None, tracing_enabled=True, otlp_endpoint="http://127.0.0.1:1/v1/traces")
    )
    tracing.start()

    assert tracing.enabled
    await tracing.stop()
    assert not tracing.enabled
