"""Fault injection in the mock services, reached through the admin routes of the application.

The services keep their own rules and answer to the token of the application. This only carries
the questions and the rules to them, and says when one of them cannot be reached.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from typing import Any, Literal

import httpx2
import structlog
from pydantic import BaseModel, Field

from app.api.errors import ApiError

log = structlog.get_logger(__name__)

Service = Literal["orders", "refunds"]
Mode = Literal["ok", "error", "timeout", "latency"]

#: What each service can be made to fail at: its operations, by the names the tools call them.
TARGETS: dict[str, tuple[str, ...]] = {
    "orders": ("get_order", "cancel_order"),
    "refunds": ("check_eligibility", "create_refund"),
}
MODES: tuple[Mode, ...] = ("ok", "error", "timeout", "latency")
TITLES = {"orders": "заказов", "refunds": "возвратов"}
TIMEOUT_SECONDS = 5.0


class ChaosRule(BaseModel):
    """One fault: what operation, in what way, for which requests, how many times."""

    target: str = Field(min_length=1, max_length=64)
    mode: Mode = "ok"
    #: `*` matches every request; otherwise one subject, such as an order number.
    scope: str = Field(default="*", max_length=64)
    latency_ms: int = Field(default=0, ge=0, le=120_000)
    #: How many requests are affected before the rule removes itself; 0 means always.
    times: int = Field(default=0, ge=0, le=10_000)


class ChaosRequest(BaseModel):
    service: Service
    rules: list[ChaosRule] = Field(default_factory=list, max_length=20)


class Chaos:
    def __init__(
        self,
        urls: Mapping[str, str],
        token: str | None,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
        timeout_seconds: float = TIMEOUT_SECONDS,
    ) -> None:
        self._urls = dict(urls)
        self._token = token
        self._transport = transport
        self._timeout = timeout_seconds

    async def state(self) -> dict[str, Any]:
        """The rules of every service. One that cannot be reached says so; the rest are read."""
        return {
            "targets": {name: list(TARGETS[name]) for name in self._urls},
            "modes": list(MODES),
            "services": {name: await self._rules_of(name) for name in self._urls},
        }

    async def replace(self, service: str, rules: list[ChaosRule]) -> dict[str, Any]:
        """Make these the rules of one service, in the place of those it had."""
        if service not in TARGETS or service not in self._urls:
            raise ApiError(422, "unknown_service", f"Нет сервиса {service!r}.")
        for rule in rules:
            if rule.target not in TARGETS[service]:
                raise ApiError(
                    422,
                    "unknown_target",
                    f"У сервиса {TITLES[service]} нет операции {rule.target!r}.",
                )
        await self._call(
            service,
            "POST",
            "/chaos",
            {"rules": [rule.model_dump() for rule in rules]},
        )
        log.warning("chaos.set", service=service, rules=[rule.model_dump() for rule in rules])
        return await self.state()

    async def clear(self, service: str) -> dict[str, Any]:
        """Take every fault out of one service."""
        if service not in TARGETS or service not in self._urls:
            raise ApiError(422, "unknown_service", f"Нет сервиса {service!r}.")
        await self._call(service, "DELETE", "/chaos")
        log.warning("chaos.cleared", service=service)
        return await self.state()

    # --- Internals ---

    async def _rules_of(self, service: str) -> dict[str, Any]:
        try:
            answer = await self._call(service, "GET", "/chaos")
        except ApiError as error:
            return {"rules": [], "available": False, "error": error.message}
        return {"rules": answer.get("rules", []), "available": True}

    async def _call(
        self, service: str, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if self._token is None:
            raise ApiError(
                503, "not_configured", "В .env нет ADMIN_TOKEN: сервисы не примут запрос."
            )
        try:
            async with httpx2.AsyncClient(
                base_url=self._urls[service],
                headers={"X-Admin-Token": self._token},
                transport=self._transport,
                timeout=self._timeout,
            ) as client:
                response = await client.request(method, path, json=body)
        except httpx2.HTTPError as error:
            raise ApiError(
                503,
                "service_unavailable",
                f"Сервис {TITLES[service]} не отвечает: {type(error).__name__}.",
            ) from error
        if response.status_code != 200:
            # What the service said, when it said it in its own shape.
            detail = response.text[:200]
            with contextlib.suppress(ValueError):
                detail = str(response.json().get("message", detail))
            raise ApiError(502, "service_refused", f"Сервис {TITLES[service]} отказал: {detail}")
        return response.json() if response.content else {}
