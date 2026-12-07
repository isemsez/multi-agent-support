"""What a real dialogue leaves behind: one trace per turn, the counters, and lines that name it."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

import pytest
from opentelemetry.trace import StatusCode, format_trace_id
from prometheus_client import generate_latest

from app.observability.tracing import INPUT, KIND, OUTPUT, Kinds
from mocks.common import ChaosRule
from tests.conftest import LogLines
from tests.helpers import Recorder
from tests.integration.orchestrator.conftest import (
    REFUND_REASON,
    Harness,
    done_of,
    of_type,
    question_of,
    routes,
    saying,
)

pytestmark = pytest.mark.integration

PHONE = "+7 912 345-67-89"
ANSWER_NODES = {
    "node.intake",
    "node.classify",
    "node.prefetch",
    "node.orient",
    "node.fill_slots",
    "node.get_order",
    "node.compose_answer",
    "node.qa_gate",
    "node.finish",
}


@dataclass
class Traced:
    harness: Harness
    recorder: Recorder


@pytest.fixture
async def traced(harness: Harness) -> AsyncIterator[Traced]:
    """The dialogue, from here on, keeps every span and every counter in memory."""
    recorder = Recorder.start()
    harness.runtime.obs = recorder.obs
    yield Traced(harness, recorder)
    await recorder.stop()


def counted(recorder: Recorder, series: str) -> bool:
    return series in generate_latest(recorder.obs.metrics.registry).decode()


async def test_an_answer_is_one_trace_from_the_message_to_the_answer(traced: Traced) -> None:
    harness, recorder = traced.harness, traced.recorder
    routes(harness.llm, "order_status", "other")

    events = await harness.send(f"Где заказ ORD-1001? Мой номер {PHONE}")

    assert done_of(events)["outcome"] == "answered"
    paths = recorder.paths()
    # One trace for the turn, and every span of it hangs under the turn.
    assert [path for path in paths if ">" not in path] == ["turn"]
    assert {path.split(">")[1] for path in paths if path.startswith("turn>")} == ANSWER_NODES
    # The model call hangs under the node that made it, the tool call likewise.
    assert "turn>node.classify>llm.router" in paths
    assert "turn>node.get_order>tool.get_order" in paths

    turn = recorder.span("turn")
    assert turn.attributes[KIND] == Kinds.AGENT.value
    assert turn.attributes["conversation.id"] == str(harness.conversation.id)
    assert turn.attributes["turn.number"] == 1
    assert turn.attributes["turn.outcome"] == "answered"
    assert turn.attributes["turn.intent"] == "order_status"
    # The customer's message and the answer, as the trace shows them: personal data masked.
    assert turn.attributes[INPUT] == "Где заказ ORD-1001? Мой номер [PHONE]"
    assert "ORD-1001" in str(turn.attributes[OUTPUT])
    assert PHONE not in json.dumps(dict(turn.attributes), ensure_ascii=False, default=str)

    router = recorder.span("llm.router")
    assert "Мой номер [PHONE]" in str(router.attributes[INPUT])
    assert router.attributes["llm.prompt_id"] == "router.classify@1"
    assert str(router.attributes[OUTPUT]).startswith("{")  # the structured decision, as it came

    # What stands between the customer and the rest is a guardrail.
    assert recorder.span("node.intake").attributes[KIND] == Kinds.GUARDRAIL.value
    assert recorder.span("node.qa_gate").attributes[KIND] == Kinds.GUARDRAIL.value

    # And counted.
    assert counted(
        recorder,
        'support_turns_total{intent="order_status",outcome="answered",variant="stable"} 1.0',
    )
    assert counted(
        recorder, 'support_tool_calls_total{error_code="none",status="ok",tool="get_order"} 1.0'
    )


async def test_a_pause_and_its_answer_are_two_traces_and_the_pause_is_not_a_failure(
    traced: Traced,
) -> None:
    harness, recorder = traced.harness, traced.recorder
    routes(harness.llm, "refund", "other")
    harness.llm.decides("slot", {"reason": None}, when=saying("из заказа ORD-1001"))
    harness.llm.decides("slot", {"reason": REFUND_REASON}, when=saying(REFUND_REASON.capitalize()))
    await harness.send("Хочу вернуть товар из заказа ORD-1001")
    recorder.clear()

    paused = await harness.send("Не подошёл размер")

    assert question_of(paused)["kind"] == "confirmation"  # type: ignore[index]
    waiting = recorder.span("node.request_confirmation")
    assert waiting.attributes["paused"] is True
    assert waiting.status.status_code == StatusCode.UNSET
    assert waiting.events == ()
    # Every span of the turn belongs to the one trace, the paused node included.
    assert {span.context.trace_id for span in recorder.exporter.get_finished_spans()} == {
        recorder.span("turn").context.trace_id
    }
    assert "turn>node.get_order>tool.get_order" in recorder.paths()
    assert "turn>node.check_eligibility>tool.check_eligibility" in recorder.paths()
    assert recorder.span("node.prepare_action").attributes["pending_action.action"] == (
        "create_refund"
    )

    recorder.clear()
    resumed = await harness.send("Да")

    assert done_of(resumed)["outcome"] == "action_created"
    # The node ran again from its start and went on: a new span, with no pause on it.
    assert "paused" not in recorder.span("node.request_confirmation").attributes
    assert "turn>node.execute_action>tool.create_refund" in recorder.paths()
    turn = recorder.span("turn")
    assert turn.attributes["turn.outcome"] == "action_created"
    assert turn.attributes["turn.llm_calls"] == 0  # a clear yes needs no model
    assert counted(
        recorder,
        'support_turns_total{intent="refund",outcome="action_created",variant="stable"} 1.0',
    )


async def test_a_failed_call_is_on_its_span_in_the_counters_and_in_the_log(
    traced: Traced, logged: LogLines
) -> None:
    harness, recorder = traced.harness, traced.recorder
    routes(harness.llm, "order_status")
    harness.orders_chaos.replace([ChaosRule(target="get_order", mode="error")])

    events = await harness.send("Где заказ ORD-1001?")

    assert question_of(events)["kind"] == "failure_choice"  # type: ignore[index]
    code = str(of_type(events, "tool")[-1].data["error_code"])
    call = recorder.span("tool.get_order")
    assert call.attributes["tool.error_code"] == code
    assert call.status.status_code == StatusCode.ERROR
    assert recorder.span("turn").attributes["turn.tool_errors"] == 1
    # The node that asks the customer what to do is paused, not failed.
    assert recorder.span("node.handle_tool_failure").attributes["paused"] is True

    failure = next(line for line in logged.read() if line["event"] == "tool.failed")
    assert (failure["tool"], failure["error_code"]) == ("get_order", code)
    assert failure["conversation_id"] == str(harness.conversation.id)
    assert counted(
        recorder,
        f'support_tool_calls_total{{error_code="{code}",status="error",tool="get_order"}} 1.0',
    )


async def test_an_order_that_is_not_there_is_a_refusal_not_a_failed_call(
    traced: Traced, logged: LogLines
) -> None:
    """The service understood the request and answered "no": the dashboards must not count it
    among the calls that did not work."""
    harness, recorder = traced.harness, traced.recorder
    routes(harness.llm, "order_status", "other")

    events = await harness.send("Где заказ ORD-9999?")

    assert done_of(events)["outcome"] == "awaiting_input"
    call = recorder.span("tool.get_order")
    assert call.attributes["tool.error_code"] == "ORDER_NOT_FOUND"
    assert call.status.status_code == StatusCode.UNSET
    assert call.events == ()
    assert counted(
        recorder,
        'support_tool_calls_total{error_code="ORDER_NOT_FOUND",status="refused",tool="get_order"}'
        " 1.0",
    )
    lines = logged.read()
    assert [line["event"] for line in lines if line["event"].startswith("tool.")] == [
        "tool.refused"
    ]


async def test_an_escalation_is_counted_by_its_reason(traced: Traced) -> None:
    harness, recorder = traced.harness, traced.recorder
    routes(harness.llm, "faq", "other")

    events = await harness.send("Хочу поговорить с оператором")

    assert done_of(events)["outcome"] == "escalated"
    turn = recorder.span("turn")
    assert turn.attributes["turn.escalation_reason"] == "USER_REQUESTED"
    assert counted(
        recorder, 'support_escalations_total{reason="USER_REQUESTED",variant="stable"} 1.0'
    )
    assert recorder.span("node.escalate").attributes["escalation.reason"] == "USER_REQUESTED"


async def test_the_lines_of_a_turn_name_the_conversation_the_turn_and_the_trace(
    traced: Traced, logged: LogLines
) -> None:
    harness, recorder = traced.harness, traced.recorder
    routes(harness.llm, "order_status", "other")

    await harness.send("Где заказ ORD-1001, код СЕКРЕТНОЕСЛОВО?")

    turn = recorder.span("turn")
    lines = logged.read()
    finished = next(line for line in lines if line["event"] == "turn.finished")
    assert finished["conversation_id"] == str(harness.conversation.id)
    assert finished["turn"] == 1
    assert finished["scenario_id"]
    # The line and the trace of one turn are found from each other.
    assert finished["trace_id"] == format_trace_id(turn.context.trace_id)
    assert finished["outcome"] == "answered"
    # `classify` and `prefetch` run side by side, so their order is not fixed.
    assert {line["node"] for line in lines if line["event"] == "node.finished"} == {
        name.removeprefix("node.") for name in ANSWER_NODES
    }
    # The step is the label the stream shows; the node is the name the graph knows.
    qa = next(line for line in lines if line.get("node") == "qa_gate")
    assert qa["step"] == "qa"
    assert qa["trace_id"] == finished["trace_id"]
    # Nothing that was said is in any line.
    assert "СЕКРЕТНОЕСЛОВО" not in json.dumps(lines, ensure_ascii=False, default=str)
