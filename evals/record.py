"""Что записано о кейсе: каждый ход, что сделано с заказом, что проверено.

Запись — простые данные: прогон можно прочитать обратно из
файла и сравнить с другим, не оставив от прогона ничего живого.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

#: Ход закончен, когда его исход — один из перечисленных; остальные ждут клиента.
CLOSED = frozenset({"answered", "action_created", "declined", "escalated", "blocked"})


@dataclass
class Tool:
    """Один вызов сервиса — как о нём рассказывает ход."""

    name: str
    status: str
    error_code: str | None = None


@dataclass
class Turn:
    """Одно сообщение клиента и всё, что из него вышло."""

    text: str
    outcome: str = ""
    intent: str | None = None
    escalation_reason: str | None = None
    waiting: str | None = None
    latency_ms: int | None = None
    ttfb_ms: int | None = None
    cost_usd: float = 0.0
    llm_calls: int = 0
    #: Вызовы модели в ходе, на которые ответил кэш повторов: стоят сколько
    #: стоили, но времени не заняли. Задержка такого хода — не из-за модели.
    cached_calls: int = 0
    tools: list[Tool] = field(default_factory=list)
    #: Что было показано клиенту, по порядку.
    said: list[str] = field(default_factory=list)
    #: Документы, которые цитируют ответы хода.
    cited: list[str] = field(default_factory=list)
    #: Каким вопросом кончился ход.
    question: str | None = None
    #: Ход, который упал и был закрыт сообщением об ошибке.
    failed: bool = False
    #: Стенд выдал в этом ходу одобрение оператора, как предписывал кейс.
    approved: bool = False

    @property
    def replayed(self) -> bool:
        """Кэш повторов ответил на ход отчасти или целиком: модельной задержки нет."""
        return self.cached_calls > 0


@dataclass
class Check:
    """Один вопрос о кейсе и ответ на него. `None` — вопроса не было."""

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
    #: Что сделано с заказом — как хранит это аудит диалога.
    actions: list[dict[str, Any]]
    #: Аудит диалога по событиям, по порядку.
    audit: list[str]
    #: Что история сохранила из сказанного — в отредактированном виде, как оно хранится.
    kept: list[str]
    #: Сбои, которые сервисы ещё держали, когда кейс кончился.
    faults_left: dict[str, list[dict[str, Any]]]
    #: Чего ожидал кейс — как записано в golden set.
    expect: dict[str, Any] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)
    #: Сам `Runner` не смог довести кейс до конца.
    error: str | None = None

    @property
    def last(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    @property
    def passed(self) -> bool:
        """На каждый вопрос, который можно было задать, ответ — да, и ничего не пошло не так."""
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
    """Что офлайн-судья сказал об одном ответе, сверив его с документами базы."""

    case_id: str
    turn: int
    question: str
    answer: str
    #: `supported`, `partial` или `unsupported`; пусто, когда судье не с чем сверять.
    groundedness: str = ""
    #: Утверждения ответа, которых нет в документах.
    unsupported: list[str] = field(default_factory=list)
    helpfulness: int | None = None
    #: Почему судья сказал об ответе то, что сказал, — одним предложением.
    comment: str = ""
    #: Почему судья не дал вердикта там, где он был нужен; пусто, когда дал.
    unjudged: str = ""
