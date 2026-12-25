"""The counters and histograms of the architecture document, each on a registry of its own.

A registry of its own lets a test read exactly what it caused, and lets the application export
one endpoint without touching whatever else the process may count.

Every counter is registered at zero for each value its labels can take. A series that is first
made by an increment is born at one, and `increase()` does not count that first one: with real
traffic nobody notices, with the few turns of a demo a dashboard reads zero after five turns.
The lists of values below are held equal to the types of the domain by the tests.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    GCCollector,
    Histogram,
    ProcessCollector,
)

#: A turn of a chat bot takes seconds, not milliseconds: the buckets go up to a slow local model.
LATENCY_BUCKETS = (
    0.25,
    0.5,
    1,
    2,
    3,
    5,
    8,
    12,
    20,
    30,
    45,
    60,
    90,
    120,
    180,
    300,
    600,
    float("inf"),
)

INTENTS = ("order_status", "refund", "cancel", "faq", "other", "unknown")
OUTCOMES = (
    "answered",
    "action_created",
    "awaiting_input",
    "clarified",
    "declined",
    "escalated",
    "blocked",
    "fallback",
)
REASONS = (
    "USER_REQUESTED",
    "UNCLEAR_REQUEST",
    "NO_RELEVANT_POLICY",
    "UNGROUNDED_ANSWER",
    "GUARDRAIL",
    "TOOL_FAILURE",
    "OUTCOME_UNKNOWN",
)
TOOLS = ("get_order", "check_eligibility", "create_refund", "cancel_order")
#: The service answered "no" to a request it understood. `CONFLICT` may also mean a failed call.
REFUSED_CODES = ("ORDER_NOT_FOUND", "NOT_CANCELLABLE", "NOT_ELIGIBLE", "CONFLICT")
#: The call did not work.
FAILED_CODES = ("SERVICE_UNAVAILABLE", "RATE_LIMITED", "INVALID_INPUT", "CONFLICT")
ROLES = ("router", "slot", "groundedness", "answer", "judge", "summary")
#: What a shadow run can differ from the live turn in.
SHADOW_DIMENSIONS = ("intent", "outcome", "cost", "latency")
#: What came of a shadow run: it was compared with the live turn, could not be run on the same
#: dialogue, or failed.
SHADOW_RESULTS = ("compared", "skipped", "failed")
QUEUE_STATUSES = ("queued", "running")

ToolStatus = Literal["ok", "refused", "error"]


class Metrics:
    def __init__(
        self,
        registry: CollectorRegistry | None = None,
        *,
        variants: Sequence[str] = ("stable",),
        models: Sequence[str] = (),
        shadow_dimensions: Sequence[str] = SHADOW_DIMENSIONS,
        rub_per_usd: float | None = None,
    ) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        # Memory and CPU of the process, for the panels next to the dialogue numbers.
        ProcessCollector(registry=self.registry)
        GCCollector(registry=self.registry)
        if rub_per_usd is not None:
            # A process that prices by a catalogue says at what rate it was read: the dashboard
            # reads the costs in dollars as roubles through it. Set once; the registry keeps it.
            Gauge(
                "support_rub_per_usd",
                "Roubles for a dollar at which the price catalogue was read",
                registry=self.registry,
            ).set(rub_per_usd)
        self.turns = Counter(
            "support_turns_total",
            "Live turns by intent, outcome and variant",
            ("intent", "outcome", "variant"),
            registry=self.registry,
        )
        self.turn_latency = Histogram(
            "support_turn_latency_seconds",
            "Time to the first visible answer and to the end of the turn",
            ("variant", "qa_mode", "stage"),
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.turn_cost = Counter(
            "support_turn_cost_usd_total",
            "Cost of a turn in US dollars; the dashboard reads it in roubles "
            "at support_rub_per_usd",
            ("intent", "outcome"),
            registry=self.registry,
        )
        self.escalations = Counter(
            "support_escalations_total",
            "Turns handed to a person, by reason",
            ("reason", "variant"),
            registry=self.registry,
        )
        self.tool_calls = Counter(
            "support_tool_calls_total",
            "Calls of the services, with what came of them",
            ("tool", "status", "error_code"),
            registry=self.registry,
        )
        self.llm_tokens = Counter(
            "support_llm_tokens_total",
            "Tokens of the model calls",
            ("model", "direction"),
            registry=self.registry,
        )
        self.llm_cost = Counter(
            "support_llm_cost_usd_total",
            "Cost of the model calls in US dollars",
            ("model", "role"),
            registry=self.registry,
        )
        self.shadow_diff = Counter(
            "support_shadow_diff_total",
            "Times a shadow run differed from the live turn, by what differed",
            ("dimension",),
            registry=self.registry,
        )
        self.shadow_runs = Counter(
            "support_shadow_runs_total",
            "Shadow runs by what came of them, and whether the run differed from the live turn",
            ("result", "differs"),
            registry=self.registry,
        )
        self.shadow_queue = Gauge(
            "support_shadow_queue_items",
            "Live turns in line for the shadow worker, by status",
            ("status",),
            registry=self.registry,
        )
        self.shadow_wait = Histogram(
            "support_shadow_queue_wait_seconds",
            "How long a live turn waited for its shadow run",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self._at_zero(variants, models, shadow_dimensions)

    def _at_zero(
        self, variants: Sequence[str], models: Sequence[str], shadows: Sequence[str]
    ) -> None:
        """Make every series there can be, at zero, before anything is counted."""
        for variant in variants:
            for intent in INTENTS:
                for outcome in OUTCOMES:
                    self.turns.labels(intent, outcome, variant)
                    self.turn_cost.labels(intent, outcome)
            for reason in REASONS:
                self.escalations.labels(reason, variant)
        for tool in TOOLS:
            self.tool_calls.labels(tool, "ok", "none")
            for code in REFUSED_CODES:
                self.tool_calls.labels(tool, "refused", code)
            for code in FAILED_CODES:
                self.tool_calls.labels(tool, "error", code)
        for model in models:
            for direction in ("prompt", "completion"):
                self.llm_tokens.labels(model, direction)
            for role in ROLES:
                self.llm_cost.labels(model, role)
        for dimension in shadows:
            self.shadow_diff.labels(dimension)
        for result in SHADOW_RESULTS:
            for differs in ("yes", "no"):
                self.shadow_runs.labels(result, differs)
        for status in QUEUE_STATUSES:
            self.shadow_queue.labels(status)

    def turn(
        self,
        *,
        intent: str | None,
        outcome: str,
        variant: str,
        qa_mode: str | None,
        latency_ms: int,
        first_visible_ms: int | None,
        escalation_reason: str | None,
        cost_usd: float = 0.0,
    ) -> None:
        self.turns.labels(intent or "unknown", outcome, variant).inc()
        self.turn_cost.labels(intent or "unknown", outcome).inc(cost_usd)
        if first_visible_ms is not None:
            self.turn_latency.labels(variant, qa_mode or "none", "first_visible").observe(
                first_visible_ms / 1000
            )
        self.turn_latency.labels(variant, qa_mode or "none", "total").observe(latency_ms / 1000)
        if escalation_reason is not None:
            self.escalations.labels(escalation_reason, variant).inc()

    def tool(
        self, name: str, *, ok: bool, error_code: str | None = None, refused: bool = False
    ) -> None:
        """`refused`: the service answered "no"; that is not a failure of the call."""
        status: ToolStatus = "ok" if ok else ("refused" if refused else "error")
        self.tool_calls.labels(name, status, error_code or "none").inc()

    def llm(
        self,
        *,
        model: str,
        role: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None:
        self.llm_tokens.labels(model, "prompt").inc(prompt_tokens)
        self.llm_tokens.labels(model, "completion").inc(completion_tokens)
        self.llm_cost.labels(model, role).inc(cost_usd)

    def shadow(self, dimension: str) -> None:
        self.shadow_diff.labels(dimension).inc()

    def shadow_run(self, *, result: str, differs: bool) -> None:
        self.shadow_runs.labels(result, "yes" if differs else "no").inc()

    def shadow_waiting(self, status: str, items: int) -> None:
        self.shadow_queue.labels(status).set(items)

    def shadow_waited(self, seconds: float) -> None:
        self.shadow_wait.observe(seconds)
