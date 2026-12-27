"""Служебные маршруты: жив ли процесс, готов ли, и что готовность сообщает о зависимостях."""

from __future__ import annotations

import time

import pytest
from redis.asyncio import Redis

from app.bootstrap import PROBE_TIMEOUT_SECONDS
from app.config import Settings
from app.main import create_app
from app.state.redis import create_redis
from tests.helpers import asgi_client
from tests.integration.api.conftest import Api, app_over

pytestmark = pytest.mark.integration


async def test_ready_when_the_schema_is_in_place(api: Api) -> None:
    response = await api.client.get("/readyz")

    assert response.status_code == 200
    report = response.json()
    assert report["status"] == "ok"
    assert report["schema"]["migrations_applied"] is True
    assert report["schema"]["checkpoints_ready"] is True
    assert (report["redis"], report["llm"]) == ("up", "not_configured")


async def test_a_missing_redis_is_reported_and_is_not_a_reason_to_refuse(api: Api) -> None:
    away: Redis = create_redis("redis://localhost:1/15")
    api.context.redis = away
    try:
        response = await api.client.get("/readyz")
    finally:
        await away.aclose()

    assert response.status_code == 200
    assert response.json()["redis"] == "down"


async def test_not_ready_without_the_schema(api: Api, empty_db_url: str) -> None:
    settings = Settings(_env_file=None, environment="test", database_url=empty_db_url)
    app = app_over(settings, api.context)
    async with asgi_client(app) as client:
        response = await client.get("/readyz")

    assert response.status_code == 503
    report = response.json()
    assert report["status"] == "not_ready"
    assert report["schema"]["migrations_applied"] is False


async def test_not_ready_when_the_database_cannot_be_reached(api: Api) -> None:
    settings = Settings(
        _env_file=None, environment="test", database_url="postgresql+psycopg://u:p@127.0.0.1:1/x"
    )
    async with asgi_client(app_over(settings, api.context)) as client:
        started = time.monotonic()
        response = await client.get("/readyz")

    assert response.status_code == 503
    report = response.json()
    assert (report["status"], report["database"]) == ("not_ready", "down")
    # Зависшая проверка — не проверка: ответ приходит за несколько секунд.
    assert time.monotonic() - started < PROBE_TIMEOUT_SECONDS * 3


async def test_while_starting_every_thing_that_needs_the_context_says_so() -> None:
    app = create_app(Settings(_env_file=None, environment="test"))
    async with asgi_client(app) as client:
        ready = await client.get("/readyz")
        talk = await client.post("/api/conversations", json={})
        alive = await client.get("/healthz")

    assert ready.json() == {"status": "starting"}
    assert ready.status_code == talk.status_code == 503
    assert talk.json()["error"]["code"] == "starting"
    assert alive.status_code == 200
