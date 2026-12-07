"""Redis: client factory, fixed-window rate limiter, per-conversation lock, cached flag reads."""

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
    # True when Redis was unreachable and the limit could not be enforced.
    degraded: bool = False


class RateLimiter:
    """Fixed-window counter.

    Fails open: without Redis the request is allowed and reported as degraded. The hard spend
    ceilings are enforced from Postgres, so an outage cannot turn into unbounded spend.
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
    """Read-through cache for a JSON object with a short TTL. Any Redis problem is a cache miss."""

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


# Deletes the key when it still holds the token that took it.
_UNLOCK = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""


class ConversationBusy(Exception):
    """A turn of this conversation is already running."""


class ConversationLock:
    """One turn at a time per conversation.

    The local set serialises turns inside one process; a short-lived key in Redis does it across
    copies. Without Redis the key is skipped and the turn goes on.
    """

    def __init__(self, redis: Redis | None, *, ttl_seconds: int = 120) -> None:
        self._redis = redis
        self._ttl_seconds = ttl_seconds
        self._local: set[str] = set()
        self._tokens: dict[str, tuple[str, str | None]] = {}

    async def claim(self, conversation_id: str) -> None:
        """Take the conversation for one turn; `ConversationBusy` if it is already taken."""
        # No await between the check and the add: nothing else can slip in.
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
            # Only the holder lets go: a key that expired and was taken again is not ours.
            await self._redis.eval(_UNLOCK, 1, key, token)

    @property
    def held(self) -> set[str]:
        return set(self._local)


async def wait_for_redis(url: str, timeout_seconds: float = 10.0) -> bool:
    """Wait until Redis answers ping or the timeout passes. Used by launchers, not by the app."""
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
