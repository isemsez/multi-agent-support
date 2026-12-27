"""Реестр сбоев: сопоставление, приоритет, правила однократного действия."""

from __future__ import annotations

import time

import pytest

from mocks.common import ChaosRegistry, ChaosRule, ServiceError
from mocks.common.admin import AdminSettings


def test_an_empty_token_in_the_environment_is_no_token(monkeypatch) -> None:
    """Как в приложении: пустая строка `ADMIN_TOKEN=` в `.env` оставляет
    admin-эндпоинты ненастроенными, а не охраняемыми пустым токеном."""
    monkeypatch.setenv("ADMIN_TOKEN", "")
    assert AdminSettings(_env_file=None).admin_token is None

    monkeypatch.setenv("ADMIN_TOKEN", "word")
    assert AdminSettings(_env_file=None).admin_token.get_secret_value() == "word"


async def test_error_rule_applies_to_its_target_and_scope() -> None:
    chaos = ChaosRegistry()
    chaos.replace([ChaosRule(target="get_order", mode="error", scope="ORD-1001")])

    await chaos.apply("get_order", "ORD-9999")
    await chaos.apply("cancel_order", "ORD-1001")

    with pytest.raises(ServiceError) as error:
        await chaos.apply("get_order", "ORD-1001")
    assert (error.value.status_code, error.value.code) == (503, "CHAOS_ERROR")


async def test_wildcard_scope_matches_every_subject() -> None:
    chaos = ChaosRegistry()
    chaos.replace([ChaosRule(target="get_order", mode="error")])

    with pytest.raises(ServiceError):
        await chaos.apply("get_order", "ORD-1001")
    with pytest.raises(ServiceError):
        await chaos.apply("get_order", None)


async def test_last_matching_rule_wins() -> None:
    chaos = ChaosRegistry()
    chaos.replace(
        [ChaosRule(target="get_order", mode="error"), ChaosRule(target="get_order", mode="ok")]
    )

    await chaos.apply("get_order", "ORD-1001")


async def test_times_consumes_the_rule() -> None:
    chaos = ChaosRegistry()
    chaos.replace([ChaosRule(target="get_order", mode="error", times=2)])

    for _ in range(2):
        with pytest.raises(ServiceError):
            await chaos.apply("get_order", "ORD-1001")

    await chaos.apply("get_order", "ORD-1001")
    assert chaos.rules() == []


async def test_latency_delays_without_failing() -> None:
    chaos = ChaosRegistry()
    chaos.replace([ChaosRule(target="get_order", mode="latency", latency_ms=150)])

    started = time.monotonic()
    await chaos.apply("get_order", "ORD-1001")

    assert time.monotonic() - started >= 0.15


async def test_timeout_uses_the_registry_timeout() -> None:
    chaos = ChaosRegistry(timeout_seconds=0.2)
    chaos.replace([ChaosRule(target="create_refund", mode="timeout")])

    started = time.monotonic()
    await chaos.apply("create_refund", "ORD-1001")

    assert time.monotonic() - started >= 0.2
