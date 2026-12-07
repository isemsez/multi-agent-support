"""What a turn emits to the API layer, and the question an interrupt leaves the customer with."""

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
    """One thing that happened in a turn; the API layer sends each as an SSE event."""

    type: EventType
    data: dict[str, Any] = field(default_factory=dict)


class Option(BaseModel):
    value: str
    label: str


class Question(BaseModel):
    """The payload of an interrupt: what the bot asks and what the customer may answer."""

    kind: Literal["confirmation", "failure_choice", "human_approval"]
    text: str
    options: list[Option] = Field(default_factory=list)
    #: The action the confirmation is about.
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
