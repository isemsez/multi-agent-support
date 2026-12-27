"""Повторы и автомат защиты перед каждым вызовом инструмента."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

import httpx2

from app.integrations.errors import ToolError, ToolErrorCode

CircuitState = Literal["closed", "open", "half_open"]


@dataclass(frozen=True, slots=True)
class BreakerPolicy:
    failures_to_open: int = 5
    window_seconds: float = 30.0
    open_seconds: float = 15.0


@dataclass(frozen=True, slots=True)
class ResiliencePolicy:
    """Тайм-ауты, повторы и автомат защиты клиента."""

    connect_seconds: float = 1.0
    read_seconds: float = 8.0
    attempts: int = 3
    first_delay: float = 0.2
    budget_seconds: float = 4.0
    breaker: BreakerPolicy = BreakerPolicy()

    def timeout(self) -> httpx2.Timeout:
        return httpx2.Timeout(self.read_seconds, connect=self.connect_seconds)


@dataclass(frozen=True, slots=True)
class ToolCallRecord:
    """Один вызов инструмента, как его видит статистика ходов, включая вызовы с отказом."""

    tool: str
    ok: bool
    latency_ms: int
    attempts: int
    error_code: ToolErrorCode | None = None


class _Open(Exception):
    """Автомат защиты отказал вызову: запроса не было."""


class CircuitBreaker:
    """При сбоях перестаёт пропускать вызовы, при
    неудачной пробе отказывает снова. Одна проба за раз."""

    def __init__(
        self, policy: BreakerPolicy, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._policy = policy
        self._clock = clock
        self._failures: list[float] = []
        self._opened_at: float | None = None
        self._probing = False

    @property
    def state(self) -> CircuitState:
        if self._opened_at is None:
            return "closed"
        return "half_open" if self._probing else "open"

    def enter(self) -> None:
        """Вызов проходит, становится пробой полуприоткрытого автомата защиты или получает отказ."""
        if self._opened_at is None:
            return
        if self._clock() - self._opened_at < self._policy.open_seconds:
            raise _Open
        if self._probing:
            raise _Open
        self._probing = True

    def record(self, failed: bool) -> None:
        now = self._clock()
        if self._probing:
            self._probing = False
            self._failures.clear()
            self._opened_at = now if failed else None
        elif failed:
            self._failures = [
                moment for moment in self._failures if now - moment <= self._policy.window_seconds
            ]
            self._failures.append(now)
            if len(self._failures) >= self._policy.failures_to_open:
                self._opened_at = now
                self._failures.clear()


class Resilience:
    """Повторяет временные сбои вызова в рамках бюджета
    времени, автомат защиты — свой на каждый инструмент."""

    def __init__(
        self,
        policy: ResiliencePolicy | None = None,
        *,
        on_call: Callable[[ToolCallRecord], None] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.policy = policy or ResiliencePolicy()
        self._on_call = on_call
        self._sleep = sleep
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}

    def state(self, tool: str) -> CircuitState:
        breaker = self._breakers.get(tool)
        return breaker.state if breaker is not None else "closed"

    async def call[T](self, tool: str, operation: Callable[[], Awaitable[T]]) -> T:
        """Выполнить `operation`. Временный `ToolError`
        повторяется; любая другая ошибка проходит насквозь."""
        breaker = self._breakers.setdefault(
            tool, CircuitBreaker(self.policy.breaker, clock=self._clock)
        )
        started = self._clock()
        deadline = started + self.policy.budget_seconds
        attempt = 0
        error: ToolError | None = None
        try:
            breaker.enter()
            while True:
                attempt += 1
                try:
                    result = await operation()
                    break
                except ToolError as failure:
                    delay = self.policy.first_delay * 2 ** (attempt - 1) * random.uniform(0.5, 1.5)
                    if (
                        not failure.transient
                        or attempt >= self.policy.attempts
                        or self._clock() + delay > deadline
                    ):
                        raise
                    await self._sleep(delay)
        except _Open:
            # Отказ — это не сбой сервиса; он не должен продлевать недоступность.
            error = ToolError(
                "SERVICE_UNAVAILABLE", tool=tool, detail="circuit is open", transient=True
            )
        except ToolError as failure:
            error = failure
            breaker.record(failure.transient)
        if error is not None:
            self._report(tool, started, attempt, error)
            raise error
        breaker.record(False)
        self._report(tool, started, attempt, None)
        return result

    def _report(self, tool: str, started: float, attempts: int, error: ToolError | None) -> None:
        if self._on_call is None:
            return
        self._on_call(
            ToolCallRecord(
                tool=tool,
                ok=error is None,
                latency_ms=round((self._clock() - started) * 1000),
                attempts=attempts,
                error_code=None if error is None else error.code,
            )
        )
