"""What is written down of a case: every turn, what was done to an order, what was checked.

A record is plain data, so that a run can be read back from its file and compared with another
without anything of the run still being alive.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

#: A turn is over when its result is one of these; the rest wait for the customer.
CLOSED = frozenset({"answered", "action_created", "declined", "escalated", "blocked"})


@dataclass
class Tool:
    """One call of a service, as the turn tells of it."""

    name: str
    status: str
    error_code: str | None = None


@dataclass
class Turn:
    """One message of the customer, and all that came of it."""

    text: str
    outcome: str = ""
    intent: str | None = None
    escalation_reason: str | None = None
    waiting: str | None = None
    latency_ms: int | None = None
    ttfb_ms: int | None = None
    cost_usd: float = 0.0
    llm_calls: int = 0
    #: Model calls of the turn that the replay cache answered: they cost what they cost, and
    #: took no time — the latency of such a turn is not the model's.
    cached_calls: int = 0
    tools: list[Tool] = field(default_factory=list)
    #: What the customer was shown, in order.
    said: list[str] = field(default_factory=list)
    #: The documents the answers of the turn cite.
    cited: list[str] = field(default_factory=list)
    #: The kind of the question the turn ended with.
    question: str | None = None
    #: A turn that crashed, and was closed with the message of a failure.
    failed: bool = False
    #: The eval gave an operator's approval in this turn, as the case said to.
    approved: bool = False

    @property
    def replayed(self) -> bool:
        """Answered from the replay cache in part or in whole: no latency of the model's."""
        return self.cached_calls > 0


@dataclass
class Check:
    """One question about a case, and its answer. `None`: there was nothing to ask."""

    name: str
    passed: bool | None
    detail: str = ""


@dataclass
class CaseResult:
    id: str
    family: str
    tags: list[str]
    customer: str
    turns: list[Turn]
    #: What was done to an order, as the audit of the dialogue keeps it.
    actions: list[dict[str, Any]]
    #: The audit of the dialogue, by event, in order.
    audit: list[str]
    #: What the history kept of what was said: redacted, as it is stored.
    kept: list[str]
    #: The faults the services still held when the case was over.
    faults_left: dict[str, list[dict[str, Any]]]
    #: What the case expected, as it was written in the golden set.
    expect: dict[str, Any] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)
    #: The runner itself could not carry the case to its end.
    error: str | None = None

    @property
    def last(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    @property
    def passed(self) -> bool:
        """Every question that could be asked was answered yes, and nothing went wrong."""
        return self.error is None and all(check.passed is not False for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CaseResult:
        return cls(
            **{key: value for key, value in data.items() if key not in ("turns", "checks")},
            turns=[
                Turn(**{**turn, "tools": [Tool(**tool) for tool in turn["tools"]]})
                for turn in data["turns"]
            ],
            checks=[Check(**check) for check in data["checks"]],
        )


@dataclass
class Judgement:
    """What the offline judge said of one answer, written against the documents of the base."""

    case_id: str
    turn: int
    question: str
    answer: str
    #: `supported`, `partial` or `unsupported`; empty where there was nothing to judge against.
    groundedness: str = ""
    #: The claims of the answer that the documents do not carry.
    unsupported: list[str] = field(default_factory=list)
    helpfulness: int | None = None
    #: Why the judge said of one answer what it said, in a sentence.
    comment: str = ""
    #: Why the judge gave no verdict where one was called for; empty when it gave one.
    unjudged: str = ""
