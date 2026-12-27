"""Повторы внутри бюджета времени и автомат защиты на подставной операции."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import pytest

from app.integrations.errors import ToolError
from app.integrations.resilience import (
    BreakerPolicy,
    Resilience,
    ResiliencePolicy,
    ToolCallRecord,
)

GET_ORDER = "orders.get_order"
CREATE_REFUND = "refunds.create_refund"


@dataclass
class Clock:
    now: float = 1000.0

    def __call__(self) -> float:
        return self.now


@dataclass
class Harness:
    """Экземпляры `Resilience`, у которых паузы записываются, а время идёт только по команде."""

    clock: Clock = field(default_factory=Clock)
    sleeps: list[float] = field(default_factory=list)

    def resilience(self, **options: Any) -> Resilience:
        async def sleep(delay: float) -> None:
            self.sleeps.append(delay)
            self.clock.now += delay

        return Resilience(sleep=sleep, clock=self.clock, **options)


@pytest.fixture
def harness() -> Harness:
    return Harness()


def transient() -> ToolError:
    return ToolError("SERVICE_UNAVAILABLE", tool=GET_ORDER, transient=True)


def sensitive() -> ResiliencePolicy:
    """Одна попытка и автомат защиты, размыкающийся
    при первой неудаче: каждый тест остаётся коротким."""
    return ResiliencePolicy(attempts=1, breaker=BreakerPolicy(failures_to_open=1))


async def down() -> str:
    raise transient()


async def up() -> str:
    return "ok"


async def test_transient_failures_are_retried_with_doubling_delays(harness: Harness) -> None:
    calls = 0

    async def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise transient()
        return "ok"

    assert await harness.resilience().call(GET_ORDER, flaky) == "ok"

    assert calls == 3
    assert len(harness.sleeps) == 2
    assert 0.1 <= harness.sleeps[0] <= 0.3
    assert 0.2 <= harness.sleeps[1] <= 0.6


async def test_a_business_error_is_not_retried(harness: Harness) -> None:
    calls = 0

    async def missing() -> str:
        nonlocal calls
        calls += 1
        raise ToolError("ORDER_NOT_FOUND", tool=GET_ORDER)

    with pytest.raises(ToolError) as error:
        await harness.resilience().call(GET_ORDER, missing)

    assert error.value.code == "ORDER_NOT_FOUND"
    assert calls == 1
    assert harness.sleeps == []


async def test_retries_give_up_after_three_attempts(harness: Harness) -> None:
    calls = 0

    async def counting_down() -> str:
        nonlocal calls
        calls += 1
        raise transient()

    with pytest.raises(ToolError, match="SERVICE_UNAVAILABLE"):
        await harness.resilience().call(GET_ORDER, counting_down)

    assert calls == 3
    assert len(harness.sleeps) == 2


async def test_retries_stop_when_the_budget_is_spent(harness: Harness) -> None:
    calls = 0

    async def slow_failure() -> str:
        nonlocal calls
        calls += 1
        harness.clock.now += 5.0  # сама попытка съела бюджет в четыре секунды
        raise transient()

    with pytest.raises(ToolError):
        await harness.resilience().call(GET_ORDER, slow_failure)

    assert calls == 1
    assert harness.sleeps == []


async def test_breaker_opens_after_five_failures_and_refuses_without_a_request(
    harness: Harness,
) -> None:
    calls = 0

    async def counting_down() -> str:
        nonlocal calls
        calls += 1
        raise transient()

    # Одна попытка на вызов, поэтому один вызов — одна неудача для автомата защиты.
    resilience = harness.resilience(policy=ResiliencePolicy(attempts=1))
    for _ in range(4):
        with pytest.raises(ToolError):
            await resilience.call(GET_ORDER, counting_down)
    assert resilience.state(GET_ORDER) == "closed"

    with pytest.raises(ToolError):
        await resilience.call(GET_ORDER, counting_down)
    assert resilience.state(GET_ORDER) == "open"

    with pytest.raises(ToolError) as error:
        await resilience.call(GET_ORDER, counting_down)

    assert error.value.detail == "circuit is open"
    assert error.value.transient is True
    # Шестой вызов так и не дошёл до операции.
    assert calls == 5
    assert resilience.state(GET_ORDER) == "open"


async def test_a_success_closes_the_breaker_after_the_open_period(harness: Harness) -> None:
    resilience = harness.resilience(policy=sensitive())

    with pytest.raises(ToolError):
        await resilience.call(GET_ORDER, down)
    with pytest.raises(ToolError, match="circuit is open"):
        await resilience.call(GET_ORDER, up)

    harness.clock.now += BreakerPolicy().open_seconds

    assert await resilience.call(GET_ORDER, up) == "ok"
    assert resilience.state(GET_ORDER) == "closed"


async def test_a_failed_probe_reopens_the_breaker(harness: Harness) -> None:
    resilience = harness.resilience(policy=sensitive())

    with pytest.raises(ToolError):
        await resilience.call(GET_ORDER, down)
    harness.clock.now += BreakerPolicy().open_seconds

    # Первый вызов после разомкнутого периода — пробный:
    # он терпит неудачу и снова размыкает автомат защиты.
    with pytest.raises(ToolError):
        await resilience.call(GET_ORDER, down)
    with pytest.raises(ToolError, match="circuit is open"):
        await resilience.call(GET_ORDER, down)


async def test_only_one_probe_runs_at_a_time(harness: Harness) -> None:
    resilience = harness.resilience(policy=sensitive())

    with pytest.raises(ToolError):
        await resilience.call(GET_ORDER, down)
    harness.clock.now += BreakerPolicy().open_seconds

    entered, release = asyncio.Event(), asyncio.Event()

    async def probe() -> str:
        entered.set()
        await release.wait()
        return "ok"

    async def other() -> str:
        await entered.wait()
        with pytest.raises(ToolError, match="circuit is open"):
            await resilience.call(GET_ORDER, down)
        release.set()
        return "refused"

    assert await asyncio.gather(resilience.call(GET_ORDER, probe), other()) == ["ok", "refused"]
    assert resilience.state(GET_ORDER) == "closed"


async def test_failures_outside_the_window_do_not_add_up(harness: Harness) -> None:
    resilience = harness.resilience(policy=ResiliencePolicy(attempts=1))
    failures = 0

    async def counting_down() -> str:
        nonlocal failures
        failures += 1
        raise transient()

    for _ in range(4):
        with pytest.raises(ToolError):
            await resilience.call(GET_ORDER, counting_down)
    harness.clock.now += BreakerPolicy().window_seconds + 1
    for _ in range(4):
        with pytest.raises(ToolError):
            await resilience.call(GET_ORDER, counting_down)

    assert resilience.state(GET_ORDER) == "closed"
    assert failures == 8


async def test_the_breaker_is_per_tool(harness: Harness) -> None:
    resilience = harness.resilience(policy=sensitive())

    with pytest.raises(ToolError):
        await resilience.call(GET_ORDER, down)

    assert resilience.state(GET_ORDER) == "open"
    assert resilience.state(CREATE_REFUND) == "closed"
    assert await resilience.call(CREATE_REFUND, up) == "ok"


async def test_every_call_is_reported_with_its_attempts(harness: Harness) -> None:
    records: list[ToolCallRecord] = []
    resilience = harness.resilience(
        on_call=records.append, policy=ResiliencePolicy(breaker=BreakerPolicy(failures_to_open=1))
    )
    calls = 0

    async def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise transient()
        return "ok"

    async def missing() -> str:
        raise ToolError("ORDER_NOT_FOUND", tool=GET_ORDER)

    await resilience.call(GET_ORDER, flaky)
    with pytest.raises(ToolError):
        await resilience.call(GET_ORDER, missing)
    # Автомат защиты размыкается на этом временном сбое и отклоняет следующий вызов.
    with pytest.raises(ToolError):
        await resilience.call(GET_ORDER, down)
    with pytest.raises(ToolError):
        await resilience.call(GET_ORDER, up)

    assert [(record.tool, record.ok, record.attempts, record.error_code) for record in records] == [
        (GET_ORDER, True, 2, None),
        (GET_ORDER, False, 1, "ORDER_NOT_FOUND"),
        (GET_ORDER, False, 3, "SERVICE_UNAVAILABLE"),
        # Отклонено до первого запроса.
        (GET_ORDER, False, 0, "SERVICE_UNAVAILABLE"),
    ]
    assert all(record.latency_ms >= 0 for record in records)
