"""The command that returns the mock services to their seed, as `make seed` calls it."""

from __future__ import annotations

from typing import Any

import httpx2
import pytest

from app.config import Settings, reset_settings
from scripts import reset_seed
from scripts.reset_seed import Refused

TOKEN = "token-of-the-check"


def settings(**what: Any) -> Settings:
    reset_settings()
    return Settings(
        _env_file=None,
        environment="test",
        admin_token=what.pop("admin_token", TOKEN),
        orders_service_url="http://orders:8001",
        refunds_service_url="http://refunds:8002",
        **what,
    )


class Services:
    """What the two mock services were asked, and what they answer to a reset.

    Chaos is switched off on them unless `chaos` is set: then there is nothing to clear, and
    they answer 404 to it.
    """

    def __init__(self, *answers: int, chaos: bool = False) -> None:
        self.answers = list(answers) or [200, 200]
        self.chaos = chaos
        self.asked: list[tuple[str, str, str, str | None]] = []

    def transport(self) -> httpx2.MockTransport:
        async def answer(request: httpx2.Request) -> httpx2.Response:
            sent = (request.url.host, request.url.path, request.headers.get("X-Admin-Token"))
            self.asked.append((request.method, *sent))
            if request.url.path == "/chaos":
                return httpx2.Response(200 if self.chaos else 404)
            status = self.answers.pop(0)
            if status != 200:
                return httpx2.Response(
                    status,
                    json={"code": "ADMIN_TOKEN_INVALID", "message": "Invalid admin token"},
                )
            return httpx2.Response(
                200, json={"code": "RESET", "message": "State restored from seed"}
            )

        return httpx2.MockTransport(answer)


async def test_the_faults_go_first_then_each_service_is_returned_and_says_so() -> None:
    services = Services(chaos=True)

    said = await reset_seed.reset(settings(), services.transport())

    assert said == {"orders": "State restored from seed", "refunds": "State restored from seed"}
    assert services.asked == [
        ("DELETE", "orders", "/chaos", TOKEN),
        ("POST", "orders", "/admin/reset", TOKEN),
        ("DELETE", "refunds", "/chaos", TOKEN),
        ("POST", "refunds", "/admin/reset", TOKEN),
    ]


async def test_with_chaos_switched_off_there_is_nothing_to_clear() -> None:
    services = Services()

    said = await reset_seed.reset(settings(), services.transport())

    assert said["orders"] == "State restored from seed"


async def test_without_a_token_nothing_is_asked() -> None:
    services = Services()

    with pytest.raises(Refused, match="no admin token is set"):
        await reset_seed.reset(settings(admin_token=None), services.transport())

    assert services.asked == []


@pytest.mark.parametrize("status", [403, 503])
async def test_a_service_that_refuses_is_named_with_what_it_said(status: int) -> None:
    with pytest.raises(
        Refused, match=rf"the orders service refused: {status} .*Invalid admin token"
    ):
        await reset_seed.reset(settings(), Services(status, 200).transport())


async def test_a_service_that_is_away_is_named_with_where() -> None:
    def away(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused", request=request)

    with pytest.raises(Refused, match=r"the orders service does not answer at http://orders:8001"):
        await reset_seed.reset(settings(), httpx2.MockTransport(away))


def test_the_command_says_what_the_services_said_and_not_the_token(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    services = Services()
    asked = reset_seed.reset

    async def through(config: Settings) -> dict[str, str]:
        return await asked(config, services.transport())

    monkeypatch.setattr(reset_seed, "reset", through)
    monkeypatch.setattr(reset_seed, "Settings", settings)

    assert reset_seed.main([]) == 0

    said = capsys.readouterr().out
    assert said.splitlines() == [
        "  orders   State restored from seed",
        "  refunds  State restored from seed",
    ]
    assert TOKEN not in said


def test_the_command_fails_and_says_why_when_a_service_is_away(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def away(settings: Settings) -> dict[str, str]:
        raise Refused("the refunds service does not answer at http://refunds:8002")

    monkeypatch.setattr(reset_seed, "reset", away)

    assert reset_seed.main([]) == 1

    assert capsys.readouterr().err.strip() == (
        "the refunds service does not answer at http://refunds:8002"
    )
