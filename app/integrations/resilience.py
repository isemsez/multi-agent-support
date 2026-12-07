"""Retries and the circuit breaker in front of every tool call."""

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
    """Timeouts, retries and the breaker of the client, as the architecture document fixes them."""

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
    """One tool call as turn statistics see it, refused calls included."""

    tool: str
    ok: bool
    latency_ms: int
    attempts: int
    error_code: ToolErrorCode | None = None


class _Open(Exception):
    """The breaker refused the call: no request was made."""


class CircuitBreaker:
    """Closes on failures, reopens on a failed probe. One probe at a time."""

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
        """Pass, become the probe of a half-open breaker, or refuse the call."""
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
    """Retries transient failures of a call inside a time budget, behind a breaker per tool."""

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
        """Run `operation`. A transient `ToolError` is retried; any other error passes through."""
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
            # A refusal is not a failure of the service; it must not extend the outage.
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
