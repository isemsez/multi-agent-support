"""Учёт вызовов модели за каждый ход: он даёт данные
статистике ходов и останавливает разогнавшегося агента."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from app.llm.types import LlmBudgetError, LlmCallRecord, Usage

_current: ContextVar[CallLedger | None] = ContextVar("llm_call_ledger", default=None)


@dataclass(slots=True)
class CallLedger:
    limit: int
    started: int = 0
    records: list[LlmCallRecord] = field(default_factory=list)
    #: Узнаёт о каждом вызове, когда тот закончился, вместе
    #: с тем, что модель видела и говорила: это трейс хода.
    on_call: Callable[[LlmCallRecord], None] | None = None

    def begin(self) -> None:
        """Считать вызов ещё до его выполнения: лимит
        останавливает траты, а не только сообщает о них."""
        if self.started >= self.limit:
            raise LlmBudgetError(f"the limit of {self.limit} model calls per turn is reached")
        self.started += 1

    def add(self, record: LlmCallRecord) -> None:
        self.records.append(record)
        if self.on_call is not None:
            self.on_call(record)

    @property
    def usage(self) -> Usage:
        total = Usage()
        for record in self.records:
            total += record.usage
        return total

    @property
    def cost_usd(self) -> float:
        return sum(record.cost_usd for record in self.records)


@contextmanager
def call_budget(
    limit: int, *, on_call: Callable[[LlmCallRecord], None] | None = None
) -> Iterator[CallLedger]:
    """Каждый вызов модели внутри блока относится к одному ходу, и `on_call` узнаёт о нём.

    Неважно, какой клиент сделал вызов: настоящий, подставная модель теста или повтор.
    """
    ledger = CallLedger(limit, on_call=on_call)
    token = _current.set(ledger)
    try:
        yield ledger
    finally:
        _current.reset(token)


def current_ledger() -> CallLedger | None:
    return _current.get()


def report(record: LlmCallRecord) -> None:
    ledger = _current.get()
    if ledger is not None:
        ledger.add(record)
