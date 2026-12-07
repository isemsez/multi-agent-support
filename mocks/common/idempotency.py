"""Exactly-once effect for mutating endpoints of the mock services."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from redis.exceptions import RedisError

from mocks.common.errors import ServiceError
from mocks.common.keyvalue import KeyValueStore


@dataclass(slots=True)
class StoredResponse:
    status_code: int
    body: dict[str, Any]
    replayed: bool = False


Handler = Callable[[], Awaitable[StoredResponse]]


def request_hash(data: dict[str, Any]) -> str:
    """Stable hash of a request: the same logical request always maps to the same hash."""
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class IdempotencyExecutor(Protocol):
    async def execute(
        self, key: str | None, request_hash: str, handler: Handler
    ) -> StoredResponse: ...


@dataclass(slots=True)
class _Record:
    request_hash: str
    # None marks a request that is still in flight.
    status_code: int | None
    body: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(
            {"hash": self.request_hash, "status": self.status_code, "body": self.body}
        )

    @classmethod
    def from_json(cls, raw: str) -> _Record:
        data = json.loads(raw)
        return cls(request_hash=data["hash"], status_code=data["status"], body=data["body"])


class IdempotencyStore:
    """Replays the first response for a repeated (key, body) pair.

    Same key with a different body and a key held by a request in flight are both conflicts.
    Without the backing store the operation is refused: executing without idempotency is worse
    than a 503.
    """

    PENDING_TTL_SECONDS = 60

    def __init__(self, kv: KeyValueStore, service: str, ttl_seconds: int = 24 * 3600) -> None:
        self._kv = kv
        self._service = service
        self._ttl_seconds = ttl_seconds

    async def execute(self, key: str | None, request_hash: str, handler: Handler) -> StoredResponse:
        if not key:
            raise ServiceError(
                400, "IDEMPOTENCY_KEY_REQUIRED", "Idempotency-Key header is required"
            )
        storage_key = f"idem:{self._service}:{key}"
        try:
            return await self._execute(storage_key, request_hash, handler)
        except RedisError:
            raise ServiceError(
                503, "IDEMPOTENCY_UNAVAILABLE", "Idempotency storage is unavailable"
            ) from None

    async def _execute(
        self, storage_key: str, request_hash: str, handler: Handler
    ) -> StoredResponse:
        existing = await self._kv.get(storage_key)
        if existing is not None:
            return self._replay(_Record.from_json(existing), request_hash)

        pending = _Record(request_hash=request_hash, status_code=None, body={})
        reserved = await self._kv.set_if_absent(
            storage_key, pending.to_json(), self.PENDING_TTL_SECONDS
        )
        if not reserved:
            raise ServiceError(409, "REQUEST_IN_PROGRESS", "The same request is already in flight")

        try:
            response = await handler()
        except BaseException:
            # A failed attempt must not hold the key, or the retry would be a conflict.
            # If this cleanup fails too, the caller gets a 503 from `execute`.
            await self._kv.delete(storage_key)
            raise
        # If storing the result fails, the effect happened but is not recorded. The caller gets a
        # 503 (unknown outcome); the business invariant of one effect per order is the backstop.
        done = _Record(
            request_hash=request_hash, status_code=response.status_code, body=response.body
        )
        await self._kv.set(storage_key, done.to_json(), self._ttl_seconds)
        return response

    def _replay(self, record: _Record, request_hash: str) -> StoredResponse:
        if record.request_hash != request_hash:
            raise ServiceError(
                409,
                "IDEMPOTENCY_KEY_REUSED",
                "Idempotency-Key was already used with another body",
            )
        if record.status_code is None:
            raise ServiceError(409, "REQUEST_IN_PROGRESS", "The same request is already in flight")
        return StoredResponse(record.status_code, record.body, replayed=True)


class UnavailableIdempotency:
    """Used when no store is configured: the call is refused, never run unprotected."""

    async def execute(self, key: str | None, request_hash: str, handler: Handler) -> StoredResponse:
        raise ServiceError(503, "IDEMPOTENCY_UNAVAILABLE", "Idempotency storage is unavailable")
