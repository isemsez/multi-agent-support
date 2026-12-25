"""Composition root: the objects the routes share, built once from the settings.

Tests build one from fakes and hand it to `create_app`.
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

#: The release a conversation's next turn runs on. The rollout module replaces it.
ReleaseOf = Callable[[Conversation], Awaitable[Release]]
#: The variant a new dialogue is given.
VariantFor = Callable[[UUID], Awaitable[str]]

Closer = Callable[[], Awaitable[None]]


async def stable(conversation: Conversation) -> Release:
    """No rollout: every conversation runs the stable variant it was created with."""
    return Release(variant=conversation.variant or "stable")


async def always_stable(conversation_id: UUID) -> str:
    return "stable"


def model_names(settings: Settings) -> list[str]:
    """The models the settings name. Their series exist from the start, at zero."""
    return [
        name
        for name in (settings.model_small, settings.model_large, settings.local_small_model)
        if name
    ]


def embedder_for(settings: Settings, redis: Redis | None) -> OllamaEmbedder:
    """The embedder, with its cache where a text embedded once is not embedded again."""
    return OllamaEmbedder(
        settings.ollama_base_url,
        settings.embedding_model,
        settings.embedding_dim,
        cache=EmbeddingCache(redis),
    )


def startup_notes(settings: Settings) -> None:
    """What is missing to use everything, said once where the one who started it reads."""
    if settings.llm_api_key is None:
        # The application starts all the same: the keyword rules work, answers need the key.
        log.warning("llm.not_configured", hint="put DEEPSEEK_API_KEY into .env")
    if settings.admin_enabled and settings.admin_token is None:
        # The console opens all the same, and its sign-in answers "not found" without a token.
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
    #: The price catalogue: what a call costs in dollars, and the rate that shows it in roubles.
    pricing: Pricing
    tools: SupportTools
    embedder: Embedder
    prompts: PromptRegistry
    orchestrator: Orchestrator
    release_of: ReleaseOf = stable
    variant_for: VariantFor = always_stable
    #: Variants, flags and rollbacks. Tests build a context without it.
    releases: Releases | None = None
    #: Watches the traffic of the candidate while it serves. Tests look by hand instead.
    canary: Canary | None = None
    #: Reaches the fault injection of the mock services for the console. Tests route it in process.
    chaos: Chaos | None = None
    closers: list[Closer] = field(default_factory=list)
    #: The time the service reads. Tests freeze it; production asks the clock.
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    #: Spans and counters of the process. `/metrics` reads its registry.
    obs: Observability = field(default_factory=lambda: Observability(Tracing(None), Metrics()))
    #: Anything a later step shares with the interface, such as the versions of the prompts.
    extra: dict[str, Any] = field(default_factory=dict)

    async def close(self) -> None:
        for closer in reversed(self.closers):
            await closer()


@asynccontextmanager
async def open_context(settings: Settings) -> AsyncIterator[AppContext]:
    """Build everything from the settings and take it apart afterwards."""
    configure_logging(settings.log_level, console=settings.log_format == "console")
    if settings.environment == "demo" and settings.admin_token is None:
        # A demo keeps no token in a file: each run makes one and shows it on the console.
        # It is printed, not logged: a secret does not belong in a line a collector keeps.
        settings.admin_token = SecretStr(secrets.token_urlsafe(24))
        print(f"\n  ADMIN_TOKEN={settings.admin_token.get_secret_value()}\n", flush=True)
    # Read once: the client prices by it, the interface shows roubles by it, and it says the rate.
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
            # Every finished customer turn is offered to the shadow queue, which keeps it when
            # the flag asks for that.
            after_turn=ShadowQueue(db, flags).offer,
        )
        checkpointer = await stack.enter_async_context(
            AsyncPostgresSaver.from_conn_string(
                settings.checkpoint_dsn, serde=checkpoint_serializer()
            )
        )
        startup_notes(settings)
        # Every variant must be able to run a turn before the first dialogue gets one.
        releases = Releases(Variants.load(), flags, runtime)
        canary: Canary | None = None
        if settings.environment != "test":
            canary = Canary(db, releases)
            stop = asyncio.Event()
            watching = asyncio.create_task(canary.watch(stop))
            # Pushed last, closed first: it stops before anything it reads is taken apart.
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
            # The services answer the fault injection to the token of the application.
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
