"""Что ход отправляет в слой API, и вопрос, с которым interrupt оставляет клиента."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

EventType = Literal[
    "step",
    "tool",
    "delta",
    "question",
    "message",
    "escalation",
    "error",
    "done",
]


@dataclass(frozen=True, slots=True)
class Event:
    """Одно событие внутри хода; слой API отправляет каждое как событие SSE."""

    type: EventType
    data: dict[str, Any] = field(default_factory=dict)


class Option(BaseModel):
    value: str
    label: str


class Question(BaseModel):
    """Полезная нагрузка interrupt: о чём спрашивает бот и что может ответить клиент."""

    kind: Literal["confirmation", "failure_choice", "human_approval"]
    text: str
    options: list[Option] = Field(default_factory=list)
    #: Действие, которое подтверждается.
    action: dict[str, Any] | None = None
    approval_id: str | None = None


CONFIRM_OPTIONS = [
    Option(value="confirm", label="Да, подтверждаю"),
    Option(value="decline", label="Нет, отмените"),
]
FAILURE_OPTIONS = [
    Option(value="retry", label="Повторить"),
    Option(value="escalate", label="Оператор"),
    Option(value="stop", label="Закрыть запрос"),
]
