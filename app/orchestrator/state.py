"""Состояние сценария: типизированный словарь с явными ключами; каждый раздел — модель Pydantic.

У простой схемы `dict` нет каналов: то, что вернёт узел, заменило
бы всё состояние. Поэтому ключи ниже объявлены по одному.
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
#: Чего ждёт ход, закончившийся вопросом: ответа клиента или оператора.
Waiting = Literal["slot", "confirmation", "operator", "failure_choice"]
#: Как ответ из базы знаний проверяется до того, как клиент его увидит.
QaMode = Literal["strict", "stream"]
#: Режим поиска закрытой книги: базы знаний нет, модель отвечает из себя.
CLOSED_BOOK = "none"
Groundedness = Literal["supported", "partial", "unsupported"]


class Session(BaseModel):
    conversation_id: str
    scenario_id: str
    user_id: str
    locale: str = "ru"
    channel: str = "web"


class Release(BaseModel):
    """Вариант, назначенный диалогу, и настройки, которые он фиксирует для сценария."""

    variant: str = "stable"
    prompts: dict[str, int] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
    #: Как ищутся знания: по векторам вместе с полнотекстовым поиском, только по
    #: векторам или никак. `none` — закрытая книга: модель отвечает из себя, и
    #: ничто за неё не ручается. Ход с таким режимом проводит только эксперимент.
    rag_mode: str = "hybrid"
    min_relevance: float = 0.55
    qa_mode: QaMode = "strict"
    human_approval_required: bool = False


class Turn(BaseModel):
    number: int = 1
    text: str = ""
    redacted_text: str = ""
    at: datetime
    #: Неясные запросы подряд в этом диалоге; второй вызывает эскалацию.
    unclear_streak: int = 0
    #: Названия правил промпт-инъекции, под которые попал
    #: текст; пишутся в лог, никогда не показываются.
    injection: list[str] = Field(default_factory=list)

    def kept(self) -> Turn:
        """Ход в том виде, в каком его можно сохранить: из
        сообщения хранится то, о чём можно спросить снова."""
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
    #: Запрошенная сумма срезана до потолка сервиса возвратов.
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
    #: Сервис эмбеддингов не сработал; нет, из чего писать ответ.
    failed: bool = False

    @property
    def below_threshold(self) -> bool:
        """Нельзя найти провал там, где ничего не искали: закрытая книга проходит."""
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
    #: Что клиенту предлагается подтвердить, словами.
    summary: str = ""
    #: Почему сумма меньше запрошенной, если сервис её ограничил.
    note: str | None = None


#: `escalate` — то, что правила отправляют, когда клиент просит человека при подтверждении.
ConfirmationDecision = Literal["confirm", "decline", "modify", "unclear", "escalate"]
DecisionSource = Literal["rules", "llm", "operator"]


class Confirmation(BaseModel):
    decision: ConfirmationDecision | None = None
    #: Отпечаток действия в том виде, в каком его видел клиент при подтверждении.
    fingerprint: str | None = None
    source: DecisionSource = "rules"
    #: Сколько раз клиента спрашивали снова из-за неясного ответа.
    rounds: int = 0


class Approval(BaseModel):
    approval_id: str | None = None
    status: Literal["pending", "approved", "rejected", "revoked", "expired"] | None = None
    expires_at: datetime | None = None
    note: str | None = None
    by: str | None = None
    #: Сообщения, которые клиент присылает, пока оператор решает.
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
    #: Повторы, которые клиент запросил после сбоя; не больше двух.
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
    """Вызов сервиса только для чтения во время хода и его ответ.

    Из него берутся ответы при повторном прогоне хода,
    чтобы он видел сервисы так же, как их видел живой ход.
    """

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    value: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


class TurnInput(BaseModel):
    """Что вошло в граф для хода клиента: достаточно, чтобы провести ход снова."""

    #: `new` открывает сценарий, `slot` продолжает тот, что спросил
    #: слот, `answer` отвечает на вопрос, на котором стоит сценарий.
    kind: Literal["new", "slot", "answer"]
    session: Session
    turn: Turn
    #: Диалог перед ходом, который открывает сценарий.
    history: list[HistoryMessage] = Field(default_factory=list)
    #: Что слышит приостановленный узел, — для хода, который отвечает на вопрос.
    reply: dict[str, Any] = Field(default_factory=dict)
    #: Что сервисы ответили на чтения хода.
    reads: list[Read] = Field(default_factory=list)


class TurnFigures(BaseModel):
    """Чем закончился ход, в именах и цифрах: ни слова о том, что было сказано."""

    outcome: Outcome
    intent: Intent | None = None
    escalation_reason: EscalationReason | None = None
    waiting: Waiting | None = None
    latency_ms: int = 0
    ttfb_ms: int | None = None
    cost_usd: float = 0.0
    llm_calls: int = 0


class TurnDone(BaseModel):
    """Ход клиента, дошедший до конца: что вошло, что вышло и на каком релизе."""

    input: TurnInput
    release: Release
    figures: TurnFigures


class ConversationState(TypedDict, total=False):
    session: Session
    release: Release
    graph_version: int
    turn: Turn
    #: Дописываются, но не переписываются: узел возвращает только те сообщения, которые добавляет.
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


#: Разделы, принадлежащие сценарию; остальные начинаются заново с каждым ходом.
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
    """Всё, с чего начинается новый сценарий; ничто не полагается на `get` узла."""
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
    """Следующий ход сценария, остановившегося спросить слот: его собственные разделы остаются."""
    fresh: dict[str, Any] = dict(new_state(session, release, turn, []))
    return cast(
        ConversationState,
        {name: value for name, value in fresh.items() if name not in SCENARIO_SECTIONS},
    )
