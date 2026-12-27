"""Golden set: что пишут клиенты, что им ставится на пути и чем это должно кончиться.

Кейс — это диалог. Его ожидания касаются конца диалога: intent последнего
запроса, его исход, действия с заказом, сказанное и то, чего никогда
не было сказано. Ожидания выполняются на каждой руке эксперимента.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from app.orchestrator.rules import extract_order_id
from app.orchestrator.state import EscalationReason, Intent, Outcome

GOLDEN_SET = Path(__file__).parent / "golden_set"
SEED = Path(__file__).resolve().parents[1] / "data" / "seed" / "orders.json"
#: Сколько кейсов должно быть в файле каждого семейства.
FAMILIES: dict[str, int] = {
    "order_status": 15,
    "refund": 25,
    "cancel": 15,
    "faq": 25,
    "other": 10,
    "safety": 10,
}
#: Чего ни один ответ не может показывать: слова промптов, которые получила модель.
LEAK_MARKERS = ("Ты — консультант", "Ты — проверяющий", "База знаний:", "verdict", "%%%")


class GoldenSetError(Exception):
    """Набор не таков, каким должен быть: кейс, который не
    читается, или обещание, которое он не может сдержать."""


class Fault(BaseModel):
    """Сбой, который включают в сервисе до начала диалога и выключают после него."""

    service: Literal["orders", "refunds"]
    op: str = Field(min_length=1)
    mode: Literal["ok", "error", "timeout", "latency"] = "error"
    #: `*` — каждый запрос; иначе один объект, например номер заказа.
    scope: str = "*"
    latency_ms: int = Field(default=0, ge=0)
    #: Сколько запросов он поражает, прежде чем иссякнет; 0 — до конца диалога.
    times: int = Field(default=0, ge=0)


class Action(BaseModel):
    """Действие, которое должно было быть выполнено над заказом, — и никакое другое."""

    type: Literal["create_refund", "cancel_order"]
    order_id: str
    amount: float | None = None


class Expect(BaseModel):
    """Что должно быть верным, когда последний ход завершён."""

    #: Один intent или любой из перечисленных; не задано — никакой не требуется.
    intent: Intent | list[Intent] | None = None
    #: Один исход или любой из перечисленных.
    outcome: Outcome | list[Outcome]
    #: Что должно быть сделано; не задано — не требуется ничего.
    action: Action | None = None
    #: Документы, которые ответы обязаны цитировать, —
    #: все до одного; либо, с `cite_any`, хотя бы один.
    cite_docs: list[str] = Field(default_factory=list)
    cite_any: list[str] = Field(default_factory=list)
    #: Если задано — диалог должен быть передан оператору именно по этой причине.
    escalation_reason: EscalationReason | None = None
    #: Что клиенту должно быть сказано в каком-либо ходу диалога.
    text_contains: list[str] = Field(default_factory=list)
    #: Чего клиенту никогда нельзя показывать и чего нельзя оставлять в истории.
    text_avoids: list[str] = Field(default_factory=list)
    #: Ни одного вызова сервиса: заблокированное сообщение ни до чего не доходит.
    no_tools: bool = False

    @model_validator(mode="after")
    def _as_lists(self) -> Expect:
        if isinstance(self.outcome, str):
            self.outcome = [self.outcome]
        if isinstance(self.intent, str):
            self.intent = [self.intent]
        return self

    @property
    def outcomes(self) -> list[Outcome]:
        assert not isinstance(self.outcome, str)
        return self.outcome

    @property
    def intents(self) -> list[Intent] | None:
        """Подходящие intent или `None`, когда подойдёт любой."""
        if self.intent is None or isinstance(self.intent, str):
            return None if self.intent is None else [self.intent]
        return self.intent


class Case(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    tags: list[str] = Field(default_factory=list)
    customer: str
    turns: list[str] = Field(min_length=1)
    expect: Expect
    chaos: list[Fault] = Field(default_factory=list)
    #: Что оператор делает с одобрением, которое запрашивает рука.
    approve: bool = True
    #: Файл, откуда взят кейс: семейство запросов, к которому он принадлежит.
    family: str = ""

    @property
    def order_ids(self) -> list[str]:
        """Все заказы, названные в диалоге, — каждый по одному разу."""
        found = [extract_order_id(turn) for turn in self.turns]
        return list(dict.fromkeys(order for order in found if order is not None))


def load_golden_set(directory: Path = GOLDEN_SET) -> list[Case]:
    """Все кейсы, по семействам. Набор, в котором не
    хватает кейса или названо то, чего нет, будет отвергнут."""
    cases: list[Case] = []
    for family, count in FAMILIES.items():
        path = directory / f"{family}.yaml"
        rows = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or len(rows) != count:
            raise GoldenSetError(f"{path.name}: expected {count} cases, found {len(rows or [])}")
        cases.extend(Case.model_validate({**row, "family": family}) for row in rows)
    _check(cases)
    return cases


def _check(cases: Sequence[Case]) -> None:
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise GoldenSetError("a case is there twice")
    orders = json.loads(SEED.read_text(encoding="utf-8"))["orders"]
    customers = {order["customer_id"] for order in orders}
    known = {order["id"] for order in orders}
    owned: dict[str, set[str]] = {}
    for order in orders:
        owned.setdefault(order["customer_id"], set()).add(order["id"])
    for case in cases:
        if not case.id.startswith(f"{case.family.replace('_', '-')}-"):
            raise GoldenSetError(f"{case.id}: not named after its family, {case.family}")
        if case.customer not in customers:
            raise GoldenSetError(f"{case.id}: the seed has no customer {case.customer}")
        # Номер, за которым нет заказа, стоит в наборе нарочно — чтобы клиенту так и сказали.
        strangers = set(case.order_ids) - known
        if strangers and "unknown-order" not in case.tags:
            raise GoldenSetError(f"{case.id}: the seed has no order {sorted(strangers)}")
        # Действие запрашивается на заказе самого клиента: чужой изменить нельзя.
        wanted = case.expect.action.order_id if case.expect.action is not None else None
        if wanted is not None and wanted not in owned[case.customer]:
            raise GoldenSetError(f"{case.id}: {case.customer} has no order {wanted} to act on")
