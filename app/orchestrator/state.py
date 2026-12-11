"""State of a scenario: a typed dictionary with explicit keys; every section is a Pydantic model.

A plain `dict` schema has no channels: what a node returns would replace the whole state. The keys
below are therefore declared one by one.
"""

from __future__ import annotations

import operator
from datetime import datetime
from typing import Annotated, Any, Literal, TypedDict, cast

from pydantic import BaseModel, Field

from app.config import GRAPH_VERSION, STATE_SCHEMA_VERSION
from app.integrations.tools import EligibilityInfo, OrderInfo

Intent = Literal["order_status", "refund", "cancel", "faq", "other"]
ScenarioStatus = Literal[
    "classifying",
    "retrieving",
    "generating",
    "slot_filling",
    "checking",
    "awaiting_confirmation",
    "awaiting_approval",
    "executing",
    "waiting_after_failure",
    "done",
    "escalated",
    "cancelled",
]
Outcome = Literal[
    "answered",
    "action_created",
    "declined",
    "clarified",
    "fallback",
    "escalated",
    "awaiting_input",
    "blocked",
]
EscalationReason = Literal[
    "UNCLEAR_REQUEST",
    "USER_REQUESTED",
    "NO_RELEVANT_POLICY",
    "UNGROUNDED_ANSWER",
    "GUARDRAIL",
    "TOOL_FAILURE",
    "OUTCOME_UNKNOWN",
]
MessageKind = Literal["answer", "question", "fallback", "escalation", "receipt"]
ActionType = Literal["create_refund", "cancel_order"]
#: What a turn that ended on a question waits for: an answer of the customer, or an operator.
Waiting = Literal["slot", "confirmation", "operator", "failure_choice"]
#: How the knowledge answer is checked before the customer sees it.
QaMode = Literal["strict", "stream"]
#: The retrieval mode of the closed book: no knowledge base, the model answers from itself.
CLOSED_BOOK = "none"
Groundedness = Literal["supported", "partial", "unsupported"]


class Session(BaseModel):
    conversation_id: str
    scenario_id: str
    user_id: str
    locale: str = "ru"
    channel: str = "web"


class Release(BaseModel):
    """The variant a conversation was assigned to and the settings it fixes for the scenario."""

    variant: str = "stable"
    prompts: dict[str, int] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
    #: How the knowledge is looked for: by vectors and full text, by vectors only, or not at
    #: all. `none` is the closed book — the model answers from itself, and nothing vouches for
    #: it — which only an experiment runs a turn with.
    rag_mode: str = "hybrid"
    min_relevance: float = 0.55
    qa_mode: QaMode = "strict"
    human_approval_required: bool = False


class Turn(BaseModel):
    number: int = 1
    text: str = ""
    redacted_text: str = ""
    at: datetime
    #: Unclear requests in a row in this conversation; the second escalates.
    unclear_streak: int = 0
    #: Names of the injection rules the text matched; logged, never shown.
    injection: list[str] = Field(default_factory=list)

    def kept(self) -> Turn:
        """The turn as it may be kept: what is stored of a message is what may be asked of again."""
        return self.model_copy(update={"text": self.redacted_text})


class HistoryMessage(BaseModel):
    role: str
    content: str
    tool: str | None = None


class RouterResult(BaseModel):
    intent: Intent
    confidence: float = Field(ge=0, le=1)
    wants_human: bool = False
    order_id: str | None = None
    reason: str | None = None
    amount: float | None = None
    source: Literal["llm", "keywords"] = "keywords"
    model: str | None = None
    prompt: str | None = None
    latency_ms: int = 0


class Scenario(BaseModel):
    intent: Intent | None = None
    status: ScenarioStatus = "classifying"
    started_turn: int = 1


class Slots(BaseModel):
    order_id: str | None = None
    reason: str | None = None
    amount: float | None = None
    #: The asked amount was cut down to the ceiling of the refund service.
    capped: bool = False


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    version: str
    position: int
    heading_path: list[str] = Field(default_factory=list)
    content: str
    score: float = 0.0
    cosine: float = 0.0

    @property
    def source(self) -> str:
        return f"{self.doc_id} v{self.version}"


class Retrieval(BaseModel):
    query: str = ""
    mode: str = "hybrid"
    relevance: float = 0.0
    min_relevance: float = 0.55
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    #: The embedding service failed; there is nothing to answer from.
    failed: bool = False

    @property
    def below_threshold(self) -> bool:
        """Nothing can be found wanting that was never looked for: the closed book passes."""
        if self.failed:
            return True
        return self.mode != CLOSED_BOOK and self.relevance < self.min_relevance


class Citation(BaseModel):
    index: int
    doc_id: str
    version: str
    position: int
    heading_path: list[str] = Field(default_factory=list)


class Draft(BaseModel):
    text: str = ""
    attempt: int = 1
    streamed: bool = False


class QaCheck(BaseModel):
    name: str
    passed: bool
    detail: str = ""


class QaReport(BaseModel):
    checks: list[QaCheck] = Field(default_factory=list)
    groundedness: Groundedness | None = None
    passed: bool | None = None
    regenerated: bool = False

    @property
    def failed_checks(self) -> list[str]:
        return [check.name for check in self.checks if not check.passed]


class PendingAction(BaseModel):
    action: ActionType
    order_id: str
    reason: str | None = None
    amount: float | None = None
    currency: str | None = None
    fingerprint: str
    idempotency_key: str
    #: What the customer is asked to confirm, in words.
    summary: str = ""
    #: Why the amount is lower than asked, when the service capped it.
    note: str | None = None


#: `escalate` is what the rules send when the customer asks for a human at a confirmation.
ConfirmationDecision = Literal["confirm", "decline", "modify", "unclear", "escalate"]
DecisionSource = Literal["rules", "llm", "operator"]


class Confirmation(BaseModel):
    decision: ConfirmationDecision | None = None
    #: Fingerprint of the action as the customer saw it when confirming.
    fingerprint: str | None = None
    source: DecisionSource = "rules"
    #: Times the customer was asked again because the answer was unclear.
    rounds: int = 0


class Approval(BaseModel):
    approval_id: str | None = None
    status: Literal["pending", "approved", "rejected", "revoked", "expired"] | None = None
    expires_at: datetime | None = None
    note: str | None = None
    by: str | None = None
    #: Messages the customer sent while the operator is deciding.
    comments: int = 0


class ToolCall(BaseModel):
    tool: str
    ok: bool
    latency_ms: int = 0
    attempts: int = 1
    error_code: str | None = None


class Failure(BaseModel):
    tool: str
    error_code: str
    detail: str = ""
    #: Retry rounds the customer asked for after the failure; two at most.
    rounds: int = 0


class Escalation(BaseModel):
    reason: EscalationReason
    summary: str = ""
    ticket_id: str | None = None


class TurnResult(BaseModel):
    outcome: Outcome = "answered"
    text: str = ""
    kind: MessageKind = "answer"
    ticket_id: str | None = None
    citations: list[Citation] = Field(default_factory=list)


class Read(BaseModel):
    """A read-only call of a service during a turn, and what it answered.

    A replay of the turn is answered from it, so that it sees the services as the live turn
    saw them.
    """

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    value: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


class TurnInput(BaseModel):
    """What went into the graph for a customer turn: enough to run the turn again."""

    #: `new` opens a scenario, `slot` goes on in one that asked for a slot, `answer` answers
    #: a question the scenario is paused on.
    kind: Literal["new", "slot", "answer"]
    session: Session
    turn: Turn
    #: The dialogue before a turn that opens a scenario.
    history: list[HistoryMessage] = Field(default_factory=list)
    #: What the paused node hears, for a turn that answers a question.
    reply: dict[str, Any] = Field(default_factory=dict)
    #: What the services answered the reads of the turn.
    reads: list[Read] = Field(default_factory=list)


class TurnFigures(BaseModel):
    """What a turn came to, in names and figures: not a word of what was said."""

    outcome: Outcome
    intent: Intent | None = None
    escalation_reason: EscalationReason | None = None
    waiting: Waiting | None = None
    latency_ms: int = 0
    ttfb_ms: int | None = None
    cost_usd: float = 0.0
    llm_calls: int = 0


class TurnDone(BaseModel):
    """A customer turn that ran to its end: what went in, what came out, and on what release."""

    input: TurnInput
    release: Release
    figures: TurnFigures


class ConversationState(TypedDict, total=False):
    session: Session
    release: Release
    graph_version: int
    turn: Turn
    #: Appended, never rewritten: a node returns only the messages it adds.
    messages: Annotated[list[HistoryMessage], operator.add]
    router: RouterResult
    scenario: Scenario
    slots: Slots
    order: OrderInfo | None
    eligibility: EligibilityInfo | None
    retrieval: Retrieval
    draft: Draft
    qa: QaReport
    pending_action: PendingAction | None
    confirmation: Confirmation
    approval: Approval
    tool_results: Annotated[list[ToolCall], operator.add]
    failure: Failure | None
    escalation: Escalation
    result: TurnResult
    schema_version: int


#: Sections that belong to the scenario; the other sections start over with every turn.
SCENARIO_SECTIONS = frozenset(
    {
        "messages",
        "scenario",
        "slots",
        "order",
        "eligibility",
        "pending_action",
        "confirmation",
        "approval",
        "tool_results",
    }
)


def new_state(
    session: Session, release: Release, turn: Turn, history: list[HistoryMessage]
) -> ConversationState:
    """Everything a new scenario starts from; nothing is left to a node's `get`."""
    return ConversationState(
        session=session,
        release=release,
        graph_version=GRAPH_VERSION,
        turn=turn,
        messages=history,
        router=RouterResult(intent="other", confidence=0.0),
        scenario=Scenario(started_turn=turn.number),
        slots=Slots(),
        order=None,
        eligibility=None,
        retrieval=Retrieval(min_relevance=release.min_relevance, mode=release.rag_mode),
        draft=Draft(),
        qa=QaReport(),
        pending_action=None,
        confirmation=Confirmation(),
        approval=Approval(),
        tool_results=[],
        failure=None,
        escalation=Escalation(reason="USER_REQUESTED"),
        result=TurnResult(),
        schema_version=STATE_SCHEMA_VERSION,
    )


def continued_state(session: Session, release: Release, turn: Turn) -> ConversationState:
    """The next turn of a scenario that stopped to ask for a slot: its own sections stay."""
    fresh: dict[str, Any] = dict(new_state(session, release, turn, []))
    return cast(
        ConversationState,
        {name: value for name, value in fresh.items() if name not in SCENARIO_SECTIONS},
    )
