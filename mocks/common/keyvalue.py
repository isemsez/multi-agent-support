"""Minimal key-value interface with a Redis and an in-memory implementation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

from redis.asyncio import Redis
from redis.exceptions import RedisError


class KeyValueStore(Protocol):
    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, ttl: int | None = None) -> None: ...

    async def set_if_absent(self, key: str, value: str, ttl: int) -> bool: ...

    async def delete(self, key: str) -> None: ...

    async def ping(self) -> bool: ...


class RedisKeyValue:
    """Redis-backed store. Redis problems surface as `RedisError`; callers decide how to fail."""

    def __init__(self, url: str) -> None:
        self._redis: Redis = Redis.from_url(url, decode_responses=True)

    async def get(self, key: str) -> str | None:
        value = await self._redis.get(key)
        return None if value is None else str(value)

    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        await self._redis.set(key, value, ex=ttl)

    async def set_if_absent(self, key: str, value: str, ttl: int) -> bool:
        return bool(await self._redis.set(key, value, nx=True, ex=ttl))

    async def delete(self, key: str) -> None:
        await self._redis.delete(key)

    async def ping(self) -> bool:
        return bool(await self._redis.ping())

    async def close(self) -> None:
        await self._redis.aclose()


@dataclass
class _Entry:
    value: str
    expires_at: float | None


class InMemoryKeyValue:
    """Store for tests and for running a mock service without Redis."""

    def __init__(self) -> None:
        self._data: dict[str, _Entry] = {}
        self.available: bool = True

    async def get(self, key: str) -> str | None:
        self._check()
        entry = self._data.get(key)
        if entry is None:
            return None
        if entry.expires_at is not None and entry.expires_at <= time.monotonic():
            del self._data[key]
            return None
        return entry.value

    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        self._check()
        expires_at = None if ttl is None else time.monotonic() + ttl
        self._data[key] = _Entry(value, expires_at)

    async def set_if_absent(self, key: str, value: str, ttl: int) -> bool:
        if await self.get(key) is not None:
            return False
        await self.set(key, value, ttl)
        return True

    async def delete(self, key: str) -> None:
        self._check()
        self._data.pop(key, None)

    async def ping(self) -> bool:
        return self.available

    def clear(self) -> None:
        self._data.clear()

    def _check(self) -> None:
        if not self.available:
            raise RedisError("in-memory store is marked unavailable")
