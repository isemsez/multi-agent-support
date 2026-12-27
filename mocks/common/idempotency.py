"""Гарантия «ровно один раз» для изменяющих эндпоинтов mock-сервисов."""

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
    """Стабильный хеш запроса: один и тот же логический запрос всегда даёт один и тот же хеш."""
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class IdempotencyExecutor(Protocol):
    async def execute(
        self, key: str | None, request_hash: str, handler: Handler
    ) -> StoredResponse: ...


@dataclass(slots=True)
class _Record:
    request_hash: str
    # None помечает запрос, который ещё выполняется.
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
    """Повторяет первый ответ для повторившейся пары (key, body).

    Один и тот же ключ с другим телом и ключ, занятый запросом в работе, — оба случая
    конфликт. Без хранилища операция отклоняется: выполнение без идемпотентности хуже, чем 503.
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
            # Неудачная попытка не должна удерживать ключ, иначе повтор оказался бы
            # конфликтом. Если не сработает и эта очистка, вызывающий получит 503 от `execute`.
            await self._kv.delete(storage_key)
            raise
        # Если сохранить результат не удалось, эффект произошёл, но не записан. Вызывающий
        # получает 503 (исход неизвестен); страховка — бизнес-инвариант одного эффекта на заказ.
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
    """Используется, когда хранилище не настроено: вызов
    отклоняется и никогда не выполняется без защиты."""

    async def execute(self, key: str | None, request_hash: str, handler: Handler) -> StoredResponse:
        raise ServiceError(503, "IDEMPOTENCY_UNAVAILABLE", "Idempotency storage is unavailable")
