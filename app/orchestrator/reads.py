"""Что сервисы ответили на вызовы только для чтения
за ход; хранится, чтобы ход можно было провести снова.

Сервисы живут дальше, пока ход стоит в очереди на повторный прогон: к тому времени может
выполниться действие следующего хода. Повторный прогон, который спросил бы их, увидел бы другой
мир. Поэтому он получает ответы живого хода, а любое различие — заслуга релиза, а не мира.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel

from app.integrations.errors import ToolError
from app.orchestrator.state import Read

#: Вызовы, которые только читают. Ответ на действие никогда не берётся из записи: при
#: повторном прогоне оно вообще не выполняется, а инструменты сообщают, что бы оно сделало.
READS = frozenset({"get_order", "check_eligibility"})

_current: ContextVar[list[Read] | None] = ContextVar("service_reads", default=None)


@contextmanager
def record_reads() -> Iterator[list[Read]]:
    """Собирает ответы на вызовы только для чтения, сделанные внутри блока."""
    reads: list[Read] = []
    token = _current.set(reads)
    try:
        yield reads
    finally:
        _current.reset(token)


def note_read(
    tool: str, args: dict[str, Any], value: Any = None, error: ToolError | None = None
) -> None:
    """Сохраняет ответ вызова только для чтения — для хода, который сейчас записывается."""
    reads = _current.get()
    if reads is None or tool not in READS:
        return
    reads.append(
        Read(
            tool=tool,
            args=args,
            value=None if error is not None else _kept(value),
            error=error.to_dict() if error is not None else None,
        )
    )


def _kept(value: Any) -> dict[str, Any] | None:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return None
