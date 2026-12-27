"""Счётчики и гистограммы, каждый — на своём реестре.

Свой реестр позволяет тесту читать ровно то, что он вызвал, а приложению
— отдавать один эндпоинт, не трогая остальное, что процесс может считать.

Каждый счётчик регистрируется с нулём для каждого значения своих меток. Ряд, который
создаёт первый инкремент, начинается с единицы, и `increase()` не считает этот первый
инкремент. При реальном трафике этого никто не заметит, а в демо из нескольких ходов
дашборд после пяти ходов покажет ноль. Списки значений ниже совпадают с типами домена.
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

#: Ход чат-бота занимает секунды, а не миллисекунды: корзины покрывают и медленную локальную модель.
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
#: Сервис ответил «нет» на запрос, который понял. `CONFLICT` может означать и несработавший вызов.
REFUSED_CODES = ("ORDER_NOT_FOUND", "NOT_CANCELLABLE", "NOT_ELIGIBLE", "CONFLICT")
#: Вызов не сработал.
FAILED_CODES = ("SERVICE_UNAVAILABLE", "RATE_LIMITED", "INVALID_INPUT", "CONFLICT")
ROLES = ("router", "slot", "groundedness", "answer", "judge", "summary")
#: По чему прогон тени может расходиться с живым ходом.
SHADOW_DIMENSIONS = ("intent", "outcome", "cost", "latency")
#: Чем кончился прогон тени: его сравнили с живым ходом,
#: не смогли прогнать на том же диалоге или он упал.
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
        # Память и CPU процесса — для панелей рядом с цифрами диалогов.
        ProcessCollector(registry=self.registry)
        GCCollector(registry=self.registry)
        if rub_per_usd is not None:
            # Процесс, который считает цены по каталогу, сообщает курс, по
            # которому каталог прочитан: по нему дашборд переводит долларовые
            # стоимости в рубли. Ставится один раз; реестр его хранит.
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
        """Создать в нуле все ряды, какие могут быть, до того, как что-то посчитано."""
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
        """`refused`: сервис ответил «нет»; это не сбой вызова."""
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
