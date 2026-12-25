"""The application over the fake model, the mock services, real Postgres and real Redis."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx2
import pytest
from fastapi import FastAPI
from pydantic import SecretStr
from redis.asyncio import Redis

from app.config import Settings
from app.context import AppContext
from app.llm.pricing import ModelPrice, Pricing
from app.main import create_app
from app.state.redis import ConversationLock, RateLimiter
from tests.helpers import ANYA, Sse, asgi_client, parse_sse
from tests.integration.orchestrator.conftest import (
    START,
    Harness,
    advance,
    harness,
    routes,
    saying,
)

__all__ = [
    "ADMIN",
    "RATE",
    "START",
    "Api",
    "Harness",
    "advance",
    "api",
    "app_over",
    "harness",
    "routes",
    "saying",
]

ADMIN = {"X-Admin-Token": "test-admin-token"}
#: Roubles for a dollar, round for the eye: the interface shows what a turn cost at this rate.
RATE = 80.0


@dataclass
class Api:
    client: httpx2.AsyncClient
    harness: Harness
    context: AppContext

    async def create(self, user_id: str | None = ANYA) -> UUID:
        response = await self.client.post("/api/conversations", json={"user_id": user_id})
        assert response.status_code == 201, response.text
        return UUID(response.json()["id"])

    async def send(self, conversation_id: UUID, text: str) -> list[Sse]:
        response = await self.client.post(
            f"/api/conversations/{conversation_id}/messages", json={"text": text}
        )
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        return parse_sse(response.text)

    async def state(self, conversation_id: UUID) -> dict[str, Any]:
        response = await self.client.get(f"/api/conversations/{conversation_id}")
        assert response.status_code == 200, response.text
        return dict(response.json())


def app_over(settings: Settings, context: AppContext) -> FastAPI:
    """The application over a context, as a running process has it; no lifespan needed."""
    app = create_app(settings, context=context)
    app.state.context = context  # the in-process client does not run the lifespan
    return app


@pytest.fixture
async def api(harness: Harness, redis_client: Redis, test_db_url: str) -> AsyncIterator[Api]:
    # The settings name the test database: `/readyz` asks the one they name, and a test must
    # not read the schema of the development one.
    settings = Settings(
        _env_file=None,
        environment="test",
        database_url=test_db_url,
        admin_enabled=True,
        admin_token=SecretStr("test-admin-token"),
    )
    runtime = harness.runtime
    context = AppContext(
        settings=settings,
        db=harness.db,
        store=harness.store,
        redis=redis_client,
        limiter=RateLimiter(redis_client),
        lock=ConversationLock(redis_client),
        llm=harness.llm,
        pricing=Pricing({}, ModelPrice(0.0, 0.0, 0.0), rub_per_usd=RATE),
        tools=harness.tools,
        embedder=runtime.embedder,
        prompts=runtime.prompts,
        orchestrator=harness.orchestrator,
        clock=lambda: harness.clock[0],
    )
    # As in a running process: the turns count in the registry that `/metrics` reads.
    runtime.obs = context.obs
    async with asgi_client(app_over(settings, context)) as client:
        yield Api(client=client, harness=harness, context=context)
