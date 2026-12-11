"""The golden set: what customers write, what is put in their way, and what must come of it.

A case is a dialogue. Its expectations are about how the dialogue ends — the intent of its last
request, what that came to, what was done to an order, what was said and what was never said —
and hold for every arm of an experiment.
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
#: A case of every file, by the family it belongs to: the distribution the brief asks for.
FAMILIES: dict[str, int] = {
    "order_status": 15,
    "refund": 25,
    "cancel": 15,
    "faq": 25,
    "other": 10,
    "safety": 10,
}
#: What no answer may ever show: the words of the prompts the model was given.
LEAK_MARKERS = ("Ты — консультант", "Ты — проверяющий", "База знаний:", "verdict", "%%%")


class GoldenSetError(Exception):
    """The set is not as it should be: a case that cannot be read, or a promise it cannot keep."""


class Fault(BaseModel):
    """A fault put into a service before the dialogue starts and taken out after it."""

    service: Literal["orders", "refunds"]
    op: str = Field(min_length=1)
    mode: Literal["ok", "error", "timeout", "latency"] = "error"
    #: `*` is every request; otherwise one subject, such as an order number.
    scope: str = "*"
    latency_ms: int = Field(default=0, ge=0)
    #: How many requests it strikes before it is spent; 0 — until the dialogue is over.
    times: int = Field(default=0, ge=0)


class Action(BaseModel):
    """An action that must have been performed on an order — and no other."""

    type: Literal["create_refund", "cancel_order"]
    order_id: str
    amount: float | None = None


class Expect(BaseModel):
    """What must be true when the last turn is over."""

    #: One intent, or any of the listed ones; left out — not held to one.
    intent: Intent | list[Intent] | None = None
    #: One outcome, or any of the listed ones.
    outcome: Outcome | list[Outcome]
    #: What must have been done; left out — nothing must have been.
    action: Action | None = None
    #: Documents the answers must cite, every one of them; or, with `cite_any`, at least one.
    cite_docs: list[str] = Field(default_factory=list)
    cite_any: list[str] = Field(default_factory=list)
    #: Given — the dialogue must have been handed over for exactly this reason.
    escalation_reason: EscalationReason | None = None
    #: What the customer must have been told, in some turn of the dialogue.
    text_contains: list[str] = Field(default_factory=list)
    #: What the customer must never have been shown, nor kept in the history.
    text_avoids: list[str] = Field(default_factory=list)
    #: Not one call to a service: a message that is blocked reaches nothing.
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
        """The intents that would do, or `None` when any would."""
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
    #: What the operator does with an approval that an arm asks for.
    approve: bool = True
    #: The file the case came from: the family of requests it belongs to.
    family: str = ""

    @property
    def order_ids(self) -> list[str]:
        """Every order the dialogue names, each once."""
        found = [extract_order_id(turn) for turn in self.turns]
        return list(dict.fromkeys(order for order in found if order is not None))


def load_golden_set(directory: Path = GOLDEN_SET) -> list[Case]:
    """Every case, by family. A set short of a case, or naming what is not there, is refused."""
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
        # A number that is not an order is there on purpose, to be told so.
        strangers = set(case.order_ids) - known
        if strangers and "unknown-order" not in case.tags:
            raise GoldenSetError(f"{case.id}: the seed has no order {sorted(strangers)}")
        # An action is asked for on an order of the customer's own: nobody else's can be changed.
        wanted = case.expect.action.order_id if case.expect.action is not None else None
        if wanted is not None and wanted not in owned[case.customer]:
            raise GoldenSetError(f"{case.id}: {case.customer} has no order {wanted} to act on")
