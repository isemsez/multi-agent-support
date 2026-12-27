"""Воркер тени: `python -m app.rollout.worker` (также `make shadow`).

Отдельный процесс, чтобы медленный кандидат никогда не заставлял живой ход ждать. Он берёт
ходы из очереди по одному, старшие первыми, и отвечает на порту 8003 с `/healthz` и `/metrics`.

Его вызовы моделей стоят реальных денег и экспортируются с именами, которые
использует приложение, но под job этого процесса. Ни один ход повторного
прогона не считается ходом сервиса. У повторных прогонов свой потолок на час
(`BUDGET__MAX_SHADOW_COST_PER_HOUR_USD`). Выше него воркер ждёт, а очередь растёт там, где её видно.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import structlog
import uvicorn
from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.exceptions import RedisError
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from starlette.responses import Response

from app.config import Settings, get_settings
from app.context import embedder_for, model_names
from app.integrations.tools import utc_now
from app.llm.client import OpenAiCompatibleLlm
from app.observability import Observability
from app.observability.logging import configure_logging
from app.observability.metrics import QUEUE_STATUSES, Metrics
from app.observability.tracing import Tracing
from app.orchestrator.checkpoint import checkpoint_serializer
from app.orchestrator.runner import Orchestrator
from app.orchestrator.runtime import Runtime
from app.orchestrator.state import Release, TurnDone
from app.prompts import PromptRegistry
from app.rollout.flags import SHADOW, ReleaseFlags
from app.rollout.flags import Shadow as ShadowFlag
from app.rollout.releases import Releases
from app.rollout.shadow import (
    Replay,
    ShadowTools,
    ShadowTurn,
    SilentStore,
    Spend,
    compare,
)
from app.rollout.variants import Variants
from app.runtime import run_async
from app.state.db import Database
from app.state.redis import FlagCache, create_redis
from app.state.repositories import QueuedTurn, Store

log = structlog.get_logger(__name__)

#: Отличает потоки повторных прогонов от тех, с которых возобновляются ходы клиентов.
NAMESPACE = "shadow:"
#: Как часто глубина очереди читается из базы данных.
DEPTH_EVERY = timedelta(seconds=5)


@dataclass
class Worker:
    """Берёт ходы из очереди по одному и делает их повторные прогоны."""

    store: Store
    flags: ReleaseFlags
    releases: Releases
    replay: Replay
    obs: Observability
    #: Сколько могут стоить повторные прогоны за час.
    budget_usd: float
    spend: Spend = field(default_factory=Spend)
    #: Сколько ждать перед следующим взглядом на очередь, когда в ней ничего не оказалось.
    poll_seconds: float = 1.0
    #: Теневой диалог, на котором столько времени никто не отвечал, забывается.
    idle_for: timedelta = timedelta(hours=2)
    now: Callable[[], datetime] = utc_now
    _over_budget: bool = field(default=False, repr=False)
    _depth_at: datetime | None = field(default=None, repr=False)

    @property
    def metrics(self) -> Metrics:
        return self.obs.metrics

    async def run(self, stop: asyncio.Event) -> int:
        """Делать повторные прогоны, пока не установлен `stop`.
        Начатый повторный прогон сначала доводится до конца."""
        left = await self.store.requeue_shadow()
        if left:
            log.warning("shadow.requeued", items=left, reason="a worker went down with them")
        replayed = 0
        while not stop.is_set():
            try:
                item = await self._next()
                if item is None:
                    await self._wait(stop)
                    continue
                await self._replay(item)
            except (SQLAlchemyError, RedisError) as error:
                # Хранилище недоступно. Взятое в работу остаётся помеченным как
                # запущенное: при новом старте воркера оно вернётся в очередь.
                log.warning("shadow.storage_away", error=type(error).__name__)
                await self._wait(stop)
                continue
            replayed += 1
        return replayed

    # --- Внутреннее устройство ---

    async def _next(self) -> QueuedTurn | None:
        hour_ago = self.now() - timedelta(hours=1)
        spent = self.spend.since(hour_ago)
        if spent >= self.budget_usd:
            if not self._over_budget:
                log.warning("shadow.over_budget", budget_usd=self.budget_usd, spent_usd=spent)
                self._over_budget = True
            return None
        self._over_budget = False
        item = await self.store.claim_shadow()
        if item is not None:
            waited = (self.now() - item.created_at).total_seconds()
            self.metrics.shadow_waited(max(0.0, waited))
        await self._depth()
        return item

    async def _replay(self, item: QueuedTurn) -> None:
        try:
            turn, diff = await self._run(item)
            await self.store.finish_shadow(
                item,
                status="failed" if turn.result == "failed" else "done",
                candidate=turn.model_dump(mode="json", exclude_none=True),
                diff=diff,
            )
        except IntegrityError:
            # Диалог исчез, а вместе с ним и право хранить запись о его ходе.
            log.warning("shadow.unrecorded", conversation_id=str(item.conversation_id))
            await self.store.abandon_shadow(item.id)
        except Exception:
            # Записали в лог и пошли дальше: один ход не должен останавливать идущие после него.
            log.exception("shadow.item_failed", conversation_id=str(item.conversation_id))
            await self.store.abandon_shadow(item.id)

    async def _run(self, item: QueuedTurn) -> tuple[ShadowTurn, dict[str, Any]]:
        shadow = ShadowFlag.model_validate(await self.flags.get(SHADOW))
        release: Release = await self.releases.of_name(shadow.variant)
        done = TurnDone.model_validate(item.input)
        turn = await self.replay.run(done, release=release)
        diff = compare(done.figures, turn.figures) if turn.figures is not None else {}
        differs = bool(diff)
        self.metrics.shadow_run(result=turn.result, differs=differs)
        for dimension in diff:
            self.metrics.shadow(dimension)
        if turn.figures is not None:
            self.spend.add(turn.figures.cost_usd, at=self.now())
        log.info(
            "shadow.finished",
            conversation_id=str(item.conversation_id),
            turn=item.turn_no,
            variant=release.variant,
            result=turn.result,
            reason=turn.reason,
            differs=differs,
            dimensions=sorted(diff),
            cost_usd=None if turn.figures is None else turn.figures.cost_usd,
        )
        return turn, diff

    async def _depth(self, *, force: bool = False) -> None:
        """Сообщить, какова длина очереди. Базу данных
        спрашивают не чаще, чем раз в несколько секунд."""
        now = self.now()
        if not force and self._depth_at is not None and now - self._depth_at < DEPTH_EVERY:
            return
        counts = await self.store.shadow_backlog()
        for status in QUEUE_STATUSES:
            self.metrics.shadow_waiting(status, counts.get(status, 0))
        self._depth_at = now

    async def _wait(self, stop: asyncio.Event) -> None:
        """Делать нечего: забыть то, что простаивает, сообщить длину очереди и ждать остановки."""
        await self.replay.forget(idle_for=self.idle_for)
        await self._depth(force=True)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=self.poll_seconds)


@asynccontextmanager
async def open_worker(settings: Settings) -> AsyncIterator[Worker]:
    """Собрать воркер из настроек: тень приложения, в которой нет ничего живого."""
    # Свой сервис в трейсах: повторный прогон отличают от живого хода по имени в трейсе.
    settings.service_name = f"{settings.service_name}-shadow"
    configure_logging(settings.log_level, console=settings.log_format == "console")
    obs = Observability(Tracing(settings), Metrics(models=model_names(settings)), live=False)
    obs.start()
    async with AsyncExitStack() as stack:
        stack.push_async_callback(obs.stop)
        # Два пула по одному соединению: один пишет очередь, другой не может писать вовсе.
        db = Database.connect(settings.database_url, pool_size=1, max_overflow=0)
        stack.push_async_callback(db.dispose)
        reading = Database.connect(
            settings.database_url, pool_size=1, max_overflow=0, read_only=True
        )
        stack.push_async_callback(reading.dispose)
        redis = create_redis(settings.redis_url) if settings.redis_url else None
        if redis is not None:
            stack.push_async_callback(redis.aclose)
        embedder = embedder_for(settings, redis)
        stack.push_async_callback(embedder.close)
        # Ничего необратимого здесь не запускается, а на
        # чтения отвечают так, как ответили живому ходу.
        tools = ShadowTools(settings.orders_service_url, settings.refunds_service_url)
        stack.push_async_callback(tools.close)
        llm = OpenAiCompatibleLlm(settings)
        stack.push_async_callback(llm.close)
        store = SilentStore(reading)
        runtime = Runtime(
            settings=settings,
            llm=llm,
            tools=tools,
            embedder=embedder,
            db=reading,
            store=store,
            prompts=PromptRegistry(),
            obs=obs,
        )
        flags = ReleaseFlags(db, FlagCache(redis) if redis is not None else None)
        releases = Releases(Variants.load(), flags, runtime)
        orchestrator = Orchestrator(
            runtime, InMemorySaver(serde=checkpoint_serializer()), namespace=NAMESPACE
        )
        yield Worker(
            store=Store(db),
            flags=flags,
            releases=releases,
            replay=Replay(orchestrator, tools),
            obs=obs,
            budget_usd=settings.budget.max_shadow_cost_per_hour_usd,
        )


def create_app(worker: Worker) -> FastAPI:
    """Два эндпоинта воркера: жив ли он и что успел посчитать."""
    app = FastAPI(
        title="Support bot — shadow worker", docs_url=None, redoc_url=None, openapi_url=None
    )
    app.state.worker = worker

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "service": "support-bot-shadow"}

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(
            generate_latest(worker.obs.metrics.registry), media_type=CONTENT_TYPE_LATEST
        )

    return app


async def serve() -> None:
    """Воркер и его эндпоинты на одном цикле событий. Ctrl+C
    завершает повторный прогон в работе, затем всё выключается."""
    settings = get_settings()
    async with open_worker(settings) as worker:
        server = uvicorn.Server(
            uvicorn.Config(
                create_app(worker),
                host=settings.app_host,
                port=settings.shadow_port,
                # Строки сервера идут через логирование, настроенное выше.
                log_config=None,
                log_level=settings.log_level.lower(),
                access_log=False,
            )
        )
        stop = asyncio.Event()
        running = asyncio.create_task(worker.run(stop))
        # Погибший цикл забирает свои эндпоинты с собой: ничто не вправе отвечать «ok» за него.
        running.add_done_callback(lambda _: setattr(server, "should_exit", True))
        await server.serve()
        stop.set()
        replayed = await running
        log.info("shadow.stopped", replayed=replayed)


def main() -> int:
    with contextlib.suppress(KeyboardInterrupt):
        run_async(serve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
