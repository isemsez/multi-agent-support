"""Settings and admin endpoints shared by the mock services."""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Header
from pydantic import AliasChoices, BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from mocks.common.errors import ErrorBody, ServiceError

ChaosMode = Literal["error", "timeout", "latency", "ok"]


class AdminSettings(BaseSettings):
    """Environment of a mock service. The admin token defaults to the app's `ADMIN_TOKEN`."""

    # An empty `ADMIN_TOKEN=` in `.env` is no token, as in the application.
    model_config = SettingsConfigDict(
        env_prefix="MOCK_", env_file=".env", extra="ignore", env_ignore_empty=True
    )

    chaos_enabled: bool = True
    admin_token: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("MOCK_ADMIN_TOKEN", "ADMIN_TOKEN")
    )
    redis_url: str | None = "redis://localhost:6379/0"
    state_dir: Path = Path("data/mock")
    # ISO date or timestamp; freezes the clock when set.
    now_override: str | None = None


class ChaosRule(BaseModel):
    # Operation to affect, for example "get_order" or "create_refund".
    target: str
    mode: ChaosMode = "ok"
    # "*" matches every subject; otherwise an exact subject such as an order id.
    scope: str = "*"
    latency_ms: int = Field(default=0, ge=0, le=120_000)
    # How many matching requests are affected before the rule removes itself; 0 means always.
    times: int = Field(default=0, ge=0, le=10_000)


class ChaosRules(BaseModel):
    rules: list[ChaosRule]


class ChaosRegistry:
    """Controlled faults for one service. The last matching rule wins."""

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self._rules: list[ChaosRule] = []
        self._timeout_seconds = timeout_seconds
        #: Hears of every fault that fires, with its mode and target: the metrics.
        self._on_fire: Callable[[str, str], None] | None = None

    def report_to(self, listener: Callable[[str, str], None]) -> None:
        """From now on, every fault that fires is told to `listener`, with mode and target."""
        self._on_fire = listener

    def replace(self, rules: list[ChaosRule]) -> None:
        self._rules = list(rules)

    def clear(self) -> None:
        self._rules = []

    def rules(self) -> list[ChaosRule]:
        return list(self._rules)

    async def apply(self, target: str, subject: str | None = None) -> None:
        for index in range(len(self._rules) - 1, -1, -1):
            rule = self._rules[index]
            if rule.target != target:
                continue
            if rule.scope != "*" and rule.scope != subject:
                continue
            self._consume(rule, index)
            await self._fire(rule)
            return

    def _consume(self, rule: ChaosRule, index: int) -> None:
        if rule.times == 0:
            return
        rule.times -= 1
        if rule.times == 0:
            del self._rules[index]

    async def _fire(self, rule: ChaosRule) -> None:
        if self._on_fire is not None:
            self._on_fire(rule.mode, rule.target)
        if rule.mode == "error":
            raise ServiceError(503, "CHAOS_ERROR", f"Injected failure for {rule.target}")
        seconds = self._timeout_seconds if rule.mode == "timeout" else rule.latency_ms / 1000
        if seconds > 0:
            await asyncio.sleep(seconds)


class AdminGuard:
    """Protects chaos and reset endpoints: disabled chaos answers 404, a missing token 503."""

    def __init__(self, settings: AdminSettings) -> None:
        self._settings = settings

    async def __call__(
        self, x_admin_token: Annotated[str | None, Header(alias="X-Admin-Token")] = None
    ) -> None:
        if not self._settings.chaos_enabled:
            raise ServiceError(404, "NOT_FOUND", "Chaos is disabled")
        expected = (
            self._settings.admin_token.get_secret_value() if self._settings.admin_token else None
        )
        if not expected:
            raise ServiceError(
                503, "ADMIN_TOKEN_NOT_CONFIGURED", "Set ADMIN_TOKEN to use admin endpoints"
            )
        if not secrets.compare_digest(x_admin_token or "", expected):
            raise ServiceError(403, "ADMIN_TOKEN_INVALID", "Invalid admin token")


def admin_router(
    registry: ChaosRegistry, guard: AdminGuard, on_reset: Callable[[], None]
) -> APIRouter:
    router = APIRouter(dependencies=[Depends(guard)])

    @router.get("/chaos", response_model=ChaosRules)
    async def get_chaos() -> ChaosRules:
        return ChaosRules(rules=registry.rules())

    @router.post("/chaos", response_model=ChaosRules)
    async def set_chaos(payload: ChaosRules) -> ChaosRules:
        registry.replace(payload.rules)
        return ChaosRules(rules=registry.rules())

    @router.delete("/chaos", response_model=ChaosRules)
    async def clear_chaos() -> ChaosRules:
        registry.clear()
        return ChaosRules(rules=[])

    @router.post("/admin/reset", response_model=ErrorBody)
    async def reset_state() -> ErrorBody:
        on_reset()
        return ErrorBody(code="RESET", message="State restored from seed")

    return router
