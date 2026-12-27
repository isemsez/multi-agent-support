"""Композиционный корень: объекты, которыми делятся маршруты, собранные один раз из настроек.

Тесты собирают его из подставных моделей и передают в `create_app`.
"""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import structlog
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import SecretStr
from redis.asyncio import Redis

from app.api.chaos import Chaos
from app.config import Settings
from app.integrations.tools import SupportTools
from app.llm.client import OpenAiCompatibleLlm
from app.llm.pricing import Pricing
from app.llm.types import LlmClient
from app.observability import Observability
from app.observability.logging import configure_logging
from app.observability.metrics import Metrics
from app.observability.tracing import Tracing
from app.orchestrator.checkpoint import checkpoint_serializer
from app.orchestrator.runner import Orchestrator
from app.orchestrator.runtime import Runtime
from app.orchestrator.state import Release
from app.prompts import PromptRegistry
from app.rag.embeddings import Embedder, EmbeddingCache, OllamaEmbedder
from app.rollout.canary import Canary
from app.rollout.flags import ReleaseFlags
from app.rollout.releases import Releases
from app.rollout.shadow import ShadowQueue
from app.rollout.variants import Variants
from app.state.db import Database
from app.state.models import Conversation
from app.state.redis import ConversationLock, FlagCache, RateLimiter, create_redis
from app.state.repositories import Store

log = structlog.get_logger(__name__)

#: Релиз, на котором выполнится следующий ход диалога. Его подменяет модуль внедрения.
ReleaseOf = Callable[[Conversation], Awaitable[Release]]
#: Вариант, который получает новый диалог.
VariantFor = Callable[[UUID], Awaitable[str]]

Closer = Callable[[], Awaitable[None]]


async def stable(conversation: Conversation) -> Release:
    """Без механизма внедрения: каждый диалог работает
    на стабильном варианте, с которым был создан."""
    return Release(variant=conversation.variant or "stable")


async def always_stable(conversation_id: UUID) -> str:
    return "stable"


def model_names(settings: Settings) -> list[str]:
    """Модели, названные в настройках. Их ряды существуют с самого начала и с нуля."""
    return [
        name
        for name in (settings.model_small, settings.model_large, settings.local_small_model)
        if name
    ]


def embedder_for(settings: Settings, redis: Redis | None) -> OllamaEmbedder:
    """Эмбеддер со своим кэшем: эмбеддинг текста вычисляется один раз."""
    return OllamaEmbedder(
        settings.ollama_base_url,
        settings.embedding_model,
        settings.embedding_dim,
        cache=EmbeddingCache(redis),
    )


def startup_notes(settings: Settings) -> None:
    """Чего не хватает, чтобы задействовать всё. Говорится один
    раз, там, где это прочитает тот, кто запустил приложение."""
    if settings.llm_api_key is None:
        # Приложение всё равно запускается: правила по
        # ключевым словам работают, для ответов нужен ключ.
        log.warning("llm.not_configured", hint="put DEEPSEEK_API_KEY into .env")
    if settings.admin_enabled and settings.admin_token is None:
        # Консоль всё равно открывается, а вход в неё без токена отвечает «не найдено».
        log.warning(
            "admin.not_configured", hint="set ADMIN_TOKEN in .env to use the operator console"
        )


@dataclass
class AppContext:
    settings: Settings
    db: Database
    store: Store
    redis: Redis | None
    limiter: RateLimiter | None
    lock: ConversationLock
    llm: LlmClient
    #: Каталог цен: сколько стоит вызов в долларах и курс, который переводит его в рубли.
    pricing: Pricing
    tools: SupportTools
    embedder: Embedder
    prompts: PromptRegistry
    orchestrator: Orchestrator
    release_of: ReleaseOf = stable
    variant_for: VariantFor = always_stable
    #: Варианты, флаги и откаты. Тесты собирают контекст без него.
    releases: Releases | None = None
    #: Следит за трафиком кандидата, пока тот обслуживает. В тестах смотрят вручную.
    canary: Canary | None = None
    #: Доводит до интерфейса оператора включение сбоя в
    #: mock-сервисах. В тестах это работает внутри процесса.
    chaos: Chaos | None = None
    closers: list[Closer] = field(default_factory=list)
    #: Время, которое читает сервис. Тесты его замораживают; рабочий режим спрашивает у часов.
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    #: Спаны и счётчики процесса. `/metrics` читает его реестр.
    obs: Observability = field(default_factory=lambda: Observability(Tracing(None), Metrics()))
    #: Всё, чем последующий шаг поделится с интерфейсом, — например версии промптов.
    extra: dict[str, Any] = field(default_factory=dict)

    async def close(self) -> None:
        for closer in reversed(self.closers):
            await closer()


@asynccontextmanager
async def open_context(settings: Settings) -> AsyncIterator[AppContext]:
    """Собрать всё из настроек, а после разобрать."""
    configure_logging(settings.log_level, console=settings.log_format == "console")
    if settings.environment == "demo" and settings.admin_token is None:
        # В демо токен не хранится в файле: каждый запуск создаёт новый и показывает его на консоли.
        # Токен печатается, а не пишется в лог: секрету не место в строке, которую сохранит сборщик.
        settings.admin_token = SecretStr(secrets.token_urlsafe(24))
        print(f"\n  ADMIN_TOKEN={settings.admin_token.get_secret_value()}\n", flush=True)
    # Читается один раз: клиент считает по нему стоимость,
    # интерфейс показывает в нём рубли, в нём задан курс.
    pricing = Pricing.load()
    obs = Observability(
        Tracing(settings),
        Metrics(models=model_names(settings), rub_per_usd=pricing.rub_per_usd),
    )
    obs.start()
    async with AsyncExitStack() as stack:
        stack.push_async_callback(obs.stop)
        db = Database.connect(settings.database_url, pool_size=settings.db_pool_size)
        stack.push_async_callback(db.dispose)
        redis = create_redis(settings.redis_url) if settings.redis_url else None
        if redis is not None:
            stack.push_async_callback(redis.aclose)
        embedder = embedder_for(settings, redis)
        stack.push_async_callback(embedder.close)
        tools = SupportTools(settings.orders_service_url, settings.refunds_service_url)
        stack.push_async_callback(tools.close)
        llm = OpenAiCompatibleLlm(settings, pricing=pricing)
        stack.push_async_callback(llm.close)
        store = Store(db)
        prompts = PromptRegistry()
        flags = ReleaseFlags(db, FlagCache(redis) if redis is not None else None)
        runtime = Runtime(
            settings=settings,
            llm=llm,
            tools=tools,
            embedder=embedder,
            db=db,
            store=store,
            prompts=prompts,
            obs=obs,
            # Каждый завершённый ход клиента предлагается очереди
            # тени; она сохраняет его, когда флаг этого требует.
            after_turn=ShadowQueue(db, flags).offer,
        )
        checkpointer = await stack.enter_async_context(
            AsyncPostgresSaver.from_conn_string(
                settings.checkpoint_dsn, serde=checkpoint_serializer()
            )
        )
        startup_notes(settings)
        # Каждый вариант должен уметь провести ход до того, как первый диалог его получит.
        releases = Releases(Variants.load(), flags, runtime)
        canary: Canary | None = None
        if settings.environment != "test":
            canary = Canary(db, releases)
            stop = asyncio.Event()
            watching = asyncio.create_task(canary.watch(stop))
            # Добавляется последним и закрывается первым: он
            # останавливается до того, как разберут то, что он читает.
            stack.push_async_callback(_stop_watching, watching, stop)
        log.info(
            "app.started",
            environment=settings.environment,
            tracing=settings.tracing_enabled,
            model="configured" if settings.llm_api_key else "keywords only",
            variants=releases.variants.names(),
        )
        yield AppContext(
            settings=settings,
            db=db,
            store=store,
            redis=redis,
            limiter=RateLimiter(redis) if redis is not None else None,
            lock=ConversationLock(redis),
            llm=llm,
            pricing=pricing,
            tools=tools,
            embedder=embedder,
            prompts=prompts,
            orchestrator=Orchestrator(runtime, checkpointer),
            release_of=releases.of,
            variant_for=releases.for_new,
            releases=releases,
            canary=canary,
            # Сервисы отвечают на включение сбоя только по токену приложения.
            chaos=Chaos(
                {
                    "orders": settings.orders_service_url,
                    "refunds": settings.refunds_service_url,
                },
                settings.admin_token.get_secret_value() if settings.admin_token else None,
            ),
            obs=obs,
        )


async def _stop_watching(watching: asyncio.Task[None], stop: asyncio.Event) -> None:
    stop.set()
    await watching
