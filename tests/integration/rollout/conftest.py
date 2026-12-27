"""Релизы поверх настоящего хранилища: варианты как поставляются, флаги в Postgres, их кэш в Redis.

Тень собрана так же, как её собирает воркер, — над тем же хранилищем и теми же
mock-сервисами, что используют живые ходы стенда. Тогда тест прогоняет обе её стороны.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from redis.asyncio import Redis

from app.config import Settings
from app.integrations.resilience import Resilience
from app.llm.fake import FakeLlm
from app.observability import Observability
from app.orchestrator.checkpoint import checkpoint_serializer
from app.orchestrator.runner import Orchestrator
from app.orchestrator.runtime import Runtime
from app.prompts import PromptRegistry
from app.rag.embeddings import FakeEmbedder
from app.rollout.flags import SHADOW, ReleaseFlags
from app.rollout.releases import Releases
from app.rollout.shadow import Replay, ShadowQueue, ShadowTools, SilentStore
from app.rollout.variants import Variants
from app.rollout.worker import NAMESPACE, Worker
from app.state.db import Database
from app.state.redis import FlagCache
from app.state.repositories import Store
from tests.helpers import Recorder, ServiceRouter, no_sleep
from tests.integration.orchestrator.conftest import Harness
from tests.integration.orchestrator.conftest import harness as harness

__all__ = ["Harness", "ShadowRig", "flags", "harness", "releases", "shadow"]

#: Сколько тест ждёт, пока воркер разберёт очередь, прежде чем сдаться.
PATIENCE = 20.0


@pytest.fixture
def flags(db: Database, redis_client: Redis) -> ReleaseFlags:
    return ReleaseFlags(db, FlagCache(redis_client))


@pytest.fixture
def releases(flags: ReleaseFlags, harness: Harness) -> Releases:
    """Релизы работающего процесса: каждый вариант сверяется с тем, что есть."""
    return Releases(Variants.load(), flags, harness.runtime)


@dataclass
class ShadowRig:
    """Часть тени, принадлежащая воркеру, и то, что она даёт тесту увидеть."""

    worker: Worker
    #: Модель, к которой обращаются повторы. Подставная и
    #: отдельная: кандидата можно заставить ответить иначе.
    llm: FakeLlm
    #: Что инструменты повторов просили у сервисов.
    requests: list[str]
    reading: Database
    store: SilentStore
    flags: ReleaseFlags
    releases: Releases
    harness: Harness

    async def enable(self, variant: str = "candidate") -> dict[str, Any]:
        return await self.releases.set_flag(
            SHADOW, {"enabled": True, "variant": variant}, by="admin"
        )

    async def backlog(self) -> dict[str, int]:
        return await Store(self.harness.db).shadow_backlog()

    async def runs(self) -> list[dict[str, Any]]:
        """Повторные прогоны в том порядке, в каком они шли."""
        return list(reversed(await Store(self.harness.db).shadow_runs()))

    async def drain(self) -> int:
        """Дайте воркеру доработать до пустой очереди; вернётся число повторённых ходов."""
        return await drain(self.worker, self.harness.db)


async def drain(worker: Worker, db: Database) -> int:
    """Запустите воркер и дождитесь, когда его очередь
    опустеет, затем остановите и дайте доделать взятое."""
    stop = asyncio.Event()
    task = asyncio.create_task(worker.run(stop))
    try:
        deadline = time.monotonic() + PATIENCE
        while (await Store(db).shadow_backlog()).get("queued"):
            assert not task.done(), "the worker stopped with turns still in line"
            assert time.monotonic() < deadline, "the worker did not get through the queue"
            await asyncio.sleep(0.02)
        stop.set()
        return await task
    finally:
        stop.set()
        if not task.done():
            await task


@pytest.fixture
async def shadow(
    harness: Harness, flags: ReleaseFlags, test_db_url: str
) -> AsyncIterator[ShadowRig]:
    reading = Database.connect(test_db_url, pool_size=1, max_overflow=0, read_only=True)
    requests: list[str] = []
    tools = ShadowTools(
        "http://localhost:8001",
        "http://localhost:8002",
        transport=ServiceRouter(harness.orders, harness.refunds, requests),
        resilience=Resilience(sleep=no_sleep),
    )
    recorder = Recorder.start()
    llm = FakeLlm()
    try:
        store = SilentStore(reading)
        runtime = Runtime(
            settings=Settings(_env_file=None, environment="test"),
            llm=llm,
            tools=tools,
            embedder=FakeEmbedder(),
            db=reading,
            store=store,
            prompts=PromptRegistry(),
            now=lambda: harness.clock[0],
            obs=Observability(recorder.obs.tracing, recorder.obs.metrics, live=False),
        )
        releases = Releases(Variants.load(), flags, runtime)
        orchestrator = Orchestrator(
            runtime, InMemorySaver(serde=checkpoint_serializer()), namespace=NAMESPACE
        )
        # Как делает приложение: каждый законченный ход клиента предлагается очереди.
        harness.runtime.after_turn = ShadowQueue(harness.db, flags).offer
        yield ShadowRig(
            worker=Worker(
                store=Store(harness.db),
                flags=flags,
                releases=releases,
                replay=Replay(orchestrator, tools, now=lambda: harness.clock[0]),
                obs=runtime.obs,
                budget_usd=5.0,
                poll_seconds=0.01,
                now=lambda: harness.clock[0],
            ),
            llm=llm,
            requests=requests,
            reading=reading,
            store=store,
            flags=flags,
            releases=releases,
            harness=harness,
        )
    finally:
        await tools.close()
        await recorder.stop()
        await reading.dispose()
