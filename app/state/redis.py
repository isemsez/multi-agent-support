"""Redis: фабрика клиентов, лимит частоты с фиксированным
окном, блокировка на каждый диалог, кэшированное чтение флагов."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from redis.asyncio import Redis
from redis.exceptions import RedisError

FLAGS_PREFIX = "flags:cache:"


def create_redis(url: str) -> Redis:
    return Redis.from_url(url, decode_responses=True)


@dataclass(slots=True)
class RateResult:
    allowed: bool
    remaining: int
    # True, когда Redis был недоступен и соблюсти лимит не удалось.
    degraded: bool = False


class RateLimiter:
    """Счётчик с фиксированным окном.

    При отказе пропускает: без Redis запрос разрешается и помечается как деградация. Жёсткие
    потолки трат держит Postgres, поэтому отказ не может обернуться неограниченными тратами.
    """

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def hit(self, key: str, limit: int, window_seconds: int = 60) -> RateResult:
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.incr(key)
                pipe.expire(key, window_seconds, nx=True)
                count, _ = await pipe.execute()
        except RedisError:
            return RateResult(allowed=True, remaining=limit, degraded=True)
        return RateResult(allowed=int(count) <= limit, remaining=max(0, limit - int(count)))


class FlagCache:
    """Кэш со сквозным чтением для JSON-объекта с коротким
    TTL. Любая проблема с Redis — это промах кэша."""

    def __init__(self, redis: Redis, ttl_seconds: int = 5) -> None:
        self._redis = redis
        self._ttl_seconds = ttl_seconds

    async def get(self, key: str) -> dict[str, Any] | None:
        try:
            raw = await self._redis.get(FLAGS_PREFIX + key)
        except RedisError:
            return None
        if raw is None:
            return None
        try:
            value = json.loads(raw)
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    async def set(self, key: str, value: dict[str, Any]) -> None:
        with contextlib.suppress(RedisError):
            await self._redis.set(FLAGS_PREFIX + key, json.dumps(value), ex=self._ttl_seconds)

    async def invalidate(self, key: str) -> None:
        with contextlib.suppress(RedisError):
            await self._redis.delete(FLAGS_PREFIX + key)


# Удаляет ключ, когда в нём всё ещё лежит токен, которым его взяли.
_UNLOCK = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""


class ConversationBusy(Exception):
    """Ход этого диалога уже выполняется."""


class ConversationLock:
    """Один ход за раз на каждый диалог.

    Локальное множество выстраивает ходы по одному внутри процесса; недолговечный ключ
    в Redis делает то же между копиями. Без Redis ключ пропускается, и ход продолжается.
    """

    def __init__(self, redis: Redis | None, *, ttl_seconds: int = 120) -> None:
        self._redis = redis
        self._ttl_seconds = ttl_seconds
        self._local: set[str] = set()
        self._tokens: dict[str, tuple[str, str | None]] = {}

    async def claim(self, conversation_id: str) -> None:
        """Занять диалог на один ход; `ConversationBusy`, если он уже занят."""
        # Между проверкой и добавлением нет await: ничто другое не может вклиниться.
        if conversation_id in self._local:
            raise ConversationBusy(conversation_id)
        self._local.add(conversation_id)
        key = f"lock:conv:{conversation_id}"
        token = uuid4().hex
        if self._redis is None:
            self._tokens[conversation_id] = (key, None)
            return
        try:
            taken = await self._redis.set(key, token, nx=True, ex=self._ttl_seconds)
        except RedisError:
            taken = True
        if not taken:
            self._local.discard(conversation_id)
            raise ConversationBusy(conversation_id)
        self._tokens[conversation_id] = (key, token)

    async def release(self, conversation_id: str) -> None:
        self._local.discard(conversation_id)
        key, token = self._tokens.pop(conversation_id, (None, None))
        if self._redis is None or key is None or token is None:
            return
        with contextlib.suppress(RedisError):
            # Отпускает только владелец: ключ, срок которого
            # истёк и который взяли заново, — уже не наш.
            await self._redis.eval(_UNLOCK, 1, key, token)

    @property
    def held(self) -> set[str]:
        return set(self._local)


async def wait_for_redis(url: str, timeout_seconds: float = 10.0) -> bool:
    """Ждать, пока Redis ответит на ping или истечёт
    таймаут. Нужна скриптам запуска, не приложению."""
    redis = create_redis(url)
    deadline = time.monotonic() + timeout_seconds
    try:
        while True:
            try:
                return bool(await redis.ping())
            except RedisError:
                if time.monotonic() >= deadline:
                    return False
                await asyncio.sleep(0.2)
    finally:
        await redis.aclose()
