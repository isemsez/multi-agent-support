"""Что тесты eval-стенда дают вместо того, что прогон завёл бы для себя."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI

from evals.cases import Fault
from mocks.common import ChaosRegistry
from tests.helpers import ADMIN_TOKEN, MockApps, asgi_client


class InProcessServices:
    """Mock-сервисы теста в этом же процессе — там, где
    прогон запускает настоящие в отдельных процессах.

    Они отвечают там, куда инструменты прогона стучатся, — по порту, вызовы переносит
    роутер тестов. И отдают admin-эндпоинты, через которые прогон их сбрасывает.
    """

    def __init__(self, apps: MockApps) -> None:
        self.orders = apps.orders(chaos=ChaosRegistry(timeout_seconds=0.2))
        self.refunds = apps.refunds(
            orders_app=self.orders, chaos=ChaosRegistry(timeout_seconds=0.2)
        )
        #: Сколько диалогов прогон начал заново из семени.
        self.resets = 0

    @property
    def orders_url(self) -> str:
        return "http://orders:8001"

    @property
    def refunds_url(self) -> str:
        return "http://refunds:8002"

    async def start(self) -> None:
        """Запускать нечего: сервисы уже в этом процессе."""

    async def stop(self) -> None:
        """Останавливать нечего."""

    async def reset(self) -> None:
        self.resets += 1
        for app in (self.orders, self.refunds):
            await self._ask(app, "DELETE", "/chaos")
            await self._ask(app, "POST", "/admin/reset")

    async def put(self, fault: Fault) -> None:
        app = self.orders if fault.service == "orders" else self.refunds
        rules = (await self._ask(app, "GET", "/chaos")).get("rules", [])
        await self._ask(
            app,
            "POST",
            "/chaos",
            {
                "rules": [
                    *rules,
                    {
                        "target": fault.op,
                        "mode": fault.mode,
                        "scope": fault.scope,
                        "latency_ms": fault.latency_ms,
                        "times": fault.times,
                    },
                ]
            },
        )

    async def faults(self, service: str) -> list[dict[str, Any]]:
        app = self.orders if service == "orders" else self.refunds
        return [dict(rule) for rule in (await self._ask(app, "GET", "/chaos")).get("rules", [])]

    async def _ask(
        self, app: FastAPI, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        async with asgi_client(app) as client:
            answer = await client.request(
                method, path, json=body, headers={"X-Admin-Token": ADMIN_TOKEN}
            )
        assert answer.status_code == 200, answer.text
        return dict(answer.json()) if answer.content else {}


@pytest.fixture
async def in_process(mock_apps: MockApps) -> InProcessServices:
    return InProcessServices(mock_apps)
