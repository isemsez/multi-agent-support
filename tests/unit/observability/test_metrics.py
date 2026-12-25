"""The counters of the architecture document, each readable on the registry it was made on."""

from __future__ import annotations

from typing import get_args

from prometheus_client import generate_latest

from app.integrations.errors import FAILED_CODES
from app.integrations.errors import ToolErrorCode as DomainErrorCode
from app.llm.types import LlmCallRecord, ModelRole, Usage
from app.observability.metrics import (
    FAILED_CODES as COUNTED_FAILURES,
)
from app.observability.metrics import (
    INTENTS,
    OUTCOMES,
    REASONS,
    REFUSED_CODES,
    ROLES,
    TOOLS,
    Metrics,
)
from app.observability.observer import OFF, Observability
from app.observability.tracing import Tracing
from app.orchestrator.state import ActionType, EscalationReason, Intent, Outcome


def exposition(metrics: Metrics) -> str:
    return generate_latest(metrics.registry).decode()


def test_a_turn_is_counted_with_its_time_to_the_first_visible_answer() -> None:
    obs = Observability(Tracing(None), Metrics())

    obs.turn_finished(
        intent="refund",
        outcome="action_created",
        variant="stable",
        qa_mode="strict",
        latency_ms=2400,
        first_visible_ms=900,
    )

    text = exposition(obs.metrics)
    assert (
        'support_turns_total{intent="refund",outcome="action_created",variant="stable"} 1.0' in text
    )
    # Two observations of the one histogram: the first visible answer, and the whole turn.
    first = 'qa_mode="strict",stage="first_visible",variant="stable"}'
    assert f"support_turn_latency_seconds_count{{{first} 1.0" in text
    assert (
        'support_turn_latency_seconds_count{qa_mode="strict",stage="total",variant="stable"} 1.0'
    ) in text
    # 900 ms is under the one-second bucket, and over the half-second one.
    assert (
        'support_turn_latency_seconds_bucket{le="1.0",qa_mode="strict",stage="first_visible",'
        'variant="stable"} 1.0' in text
    )
    assert (
        'support_turn_latency_seconds_bucket{le="0.5",qa_mode="strict",stage="first_visible",'
        'variant="stable"} 0.0' in text
    )
    assert 'support_turn_cost_usd_total{intent="refund",outcome="action_created"} 0.0' in text


def test_the_process_says_at_what_rate_its_catalogue_was_read() -> None:
    """The dashboard reads the costs in dollars as roubles through this rate. Only a process
    that prices by a catalogue is asked for it."""
    assert "support_rub_per_usd 82.7717" in exposition(Metrics(rub_per_usd=82.7717))
    plain = exposition(Metrics()).splitlines()
    assert not any(line.startswith("support_rub_per_usd ") for line in plain)


def test_the_buckets_reach_a_turn_as_long_as_a_slow_model_on_a_laptop() -> None:
    """Found live: a turn of 89 seconds fell into the last bucket, and its p95 read a flat
    minute. The buckets now reach ten minutes."""
    obs = Observability(Tracing(None), Metrics())
    obs.turn_finished(
        intent="faq",
        outcome="answered",
        variant="stable",
        qa_mode="strict",
        latency_ms=89_000,
        first_visible_ms=70_000,
    )

    text = exposition(obs.metrics)
    total = 'qa_mode="strict",stage="total",variant="stable"'
    assert f'support_turn_latency_seconds_bucket{{le="90.0",{total}}} 1.0' in text
    assert f'support_turn_latency_seconds_bucket{{le="60.0",{total}}} 0.0' in text
    assert f'support_turn_latency_seconds_bucket{{le="600.0",{total}}} 1.0' in text


def test_escalations_tool_calls_tokens_and_costs_are_counted_apart() -> None:
    obs = Observability(Tracing(None), Metrics())
    obs.turn_finished(
        intent=None,
        outcome="escalated",
        variant="stable",
        qa_mode=None,
        latency_ms=100,
        first_visible_ms=None,
        escalation_reason="TOOL_FAILURE",
    )
    obs.tool_finished("get_order", ok=True)
    obs.tool_finished("get_order", ok=True)
    obs.tool_finished("get_order", ok=False, error_code="SERVICE_UNAVAILABLE")
    obs.tool_finished("get_order", ok=False, error_code="ORDER_NOT_FOUND", refused=True)
    obs.llm(
        LlmCallRecord(
            role="router",
            model="deepseek-flash",
            provider="deepseek",
            prompt_id="router.v3",
            usage=Usage(prompt_tokens=120, completion_tokens=30),
            cost_usd=0.001,
            latency_ms=200,
        )
    )
    obs.shadow("intent")

    text = exposition(obs.metrics)
    assert 'support_turns_total{intent="unknown",outcome="escalated",variant="stable"} 1.0' in text
    assert 'support_escalations_total{reason="TOOL_FAILURE",variant="stable"} 1.0' in text
    assert (
        'support_tool_calls_total{error_code="SERVICE_UNAVAILABLE",status="error",tool="get_order"}'
        " 1.0"
    ) in text
    assert (
        'support_tool_calls_total{error_code="ORDER_NOT_FOUND",status="refused",tool="get_order"}'
        " 1.0"
    ) in text
    assert 'support_tool_calls_total{error_code="none",status="ok",tool="get_order"} 2.0' in text
    assert 'support_llm_tokens_total{direction="prompt",model="deepseek-flash"} 120.0' in text
    assert 'support_llm_tokens_total{direction="completion",model="deepseek-flash"} 30.0' in text
    assert 'support_llm_cost_usd_total{model="deepseek-flash",role="router"} 0.001' in text
    assert 'support_shadow_diff_total{dimension="intent"} 1.0' in text


def test_every_series_is_there_at_zero_before_anything_is_counted() -> None:
    """Found live: a series first made by an increment is born at one, and `increase()` does not
    count it. Five turns had gone by, and the dashboard read zero."""
    obs = Observability(Tracing(None), Metrics(models=("deepseek-flash",), variants=("stable",)))
    text = exposition(obs.metrics)

    for series in (
        'support_turns_total{intent="refund",outcome="action_created",variant="stable"} 0.0',
        'support_turn_cost_usd_total{intent="faq",outcome="answered"} 0.0',
        'support_escalations_total{reason="GUARDRAIL",variant="stable"} 0.0',
        'support_tool_calls_total{error_code="ORDER_NOT_FOUND",status="refused",tool="get_order"}',
        'support_tool_calls_total{error_code="CONFLICT",status="error",tool="cancel_order"}',
        'support_tool_calls_total{error_code="none",status="ok",tool="create_refund"}',
        'support_llm_tokens_total{direction="completion",model="deepseek-flash"} 0.0',
        'support_llm_cost_usd_total{model="deepseek-flash",role="judge"} 0.0',
        'support_shadow_diff_total{dimension="latency"} 0.0',
    ):
        assert series in text
    # Only what is running: no variant and no model that the settings do not name.
    assert 'variant="candidate"' not in text
    assert 'model="deepseek-v4-pro"' not in text


def test_the_values_of_the_labels_are_those_of_the_domain() -> None:
    """A value the domain can take and the counters do not know is a series born at one."""
    assert set(INTENTS) == {*get_args(Intent), "unknown"}
    assert set(OUTCOMES) == set(get_args(Outcome))
    assert set(REASONS) == set(get_args(EscalationReason))
    assert set(ROLES) == set(get_args(ModelRole))
    assert set(REFUSED_CODES) | set(COUNTED_FAILURES) == set(get_args(DomainErrorCode))
    # A conflict may be either: a request still running is a failure, the rest is a refusal.
    assert set(FAILED_CODES) - {"CONFLICT"} <= set(COUNTED_FAILURES)
    assert set(TOOLS) == {"get_order", "check_eligibility", *get_args(ActionType)}


def test_a_registry_holds_the_counters_of_the_bot_and_nothing_else() -> None:
    """The default registry has whatever the libraries of the process put there; this has not."""
    ours, theirs = exposition(Metrics()), generate_latest().decode()

    assert "support_turns_total" in ours
    assert "python_info" not in ours
    assert "support_" not in theirs


def test_off_answers_every_call_and_records_nothing() -> None:
    with OFF.node("classify") as span:
        assert span is None

    OFF.turn_finished(
        intent="faq",
        outcome="answered",
        variant="stable",
        qa_mode="strict",
        latency_ms=1,
        first_visible_ms=1,
        cost_usd=0.0025,
    )
    OFF.tool_finished("get_order", ok=True)
    OFF.shadow("intent")
    assert OFF.tracing.enabled is False


async def test_nothing_of_a_replay_counts_as_a_turn_of_the_service() -> None:
    """Its models are paid for like any other; its turns and tool calls are nobody's."""
    metrics = Metrics(models=("m",))
    obs = Observability(Tracing(None), metrics, live=False)

    obs.turn_finished(
        intent="faq",
        outcome="answered",
        variant="candidate",
        qa_mode="strict",
        latency_ms=10,
        first_visible_ms=5,
        cost_usd=0.004,
    )
    obs.tool_finished("get_order", ok=True)
    obs.llm(
        LlmCallRecord(
            role="answer",
            model="m",
            provider="fake",
            prompt_id="knowledge.answer@2",
            usage=Usage(prompt_tokens=10, completion_tokens=5),
            cost_usd=0.004,
            latency_ms=5,
        )
    )

    page = exposition(metrics).splitlines()
    for name in ("support_turns_total", "support_tool_calls_total", "support_escalations_total"):
        counted = [float(line.rsplit(" ", 1)[1]) for line in page if line.startswith(f"{name}{{")]
        assert counted and sum(counted) == 0
    assert (
        metrics.registry.get_sample_value(
            "support_llm_cost_usd_total", {"model": "m", "role": "answer"}
        )
        == 0.004
    )


def test_the_series_of_the_shadow_exist_from_the_start_at_zero() -> None:
    page = exposition(Metrics()).splitlines()

    assert {
        line.split("{")[1].split("}")[0]
        for line in page
        if line.startswith("support_shadow_runs_total{")
    } == {
        'differs="yes",result="compared"',
        'differs="no",result="compared"',
        'differs="yes",result="skipped"',
        'differs="no",result="skipped"',
        'differs="yes",result="failed"',
        'differs="no",result="failed"',
    }
    assert [line for line in page if line.startswith("support_shadow_queue_items{")] == [
        'support_shadow_queue_items{status="queued"} 0.0',
        'support_shadow_queue_items{status="running"} 0.0',
    ]
