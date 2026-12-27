"""Хранилище идемпотентности: повторы, конфликты, отказы."""

from __future__ import annotations

import json

import pytest

from mocks.common import (
    IdempotencyStore,
    InMemoryKeyValue,
    ServiceError,
    StoredResponse,
    UnavailableIdempotency,
)
from mocks.common.idempotency import request_hash


async def ok() -> StoredResponse:
    return StoredResponse(201, {"id": "RF-0001"})


async def test_replays_the_first_response_for_the_same_key_and_body() -> None:
    store = IdempotencyStore(InMemoryKeyValue(), "refunds")
    calls = 0

    async def counted() -> StoredResponse:
        nonlocal calls
        calls += 1
        return await ok()

    first = await store.execute("k1", "hash-a", counted)
    second = await store.execute("k1", "hash-a", counted)

    assert calls == 1
    assert first.replayed is False
    assert second == StoredResponse(201, {"id": "RF-0001"}, replayed=True)


async def test_same_key_with_another_body_is_a_conflict() -> None:
    store = IdempotencyStore(InMemoryKeyValue(), "refunds")
    await store.execute("k1", "hash-a", ok)

    with pytest.raises(ServiceError) as error:
        await store.execute("k1", "hash-b", ok)

    assert (error.value.status_code, error.value.code) == (409, "IDEMPOTENCY_KEY_REUSED")


async def test_missing_key_is_rejected_before_the_handler_runs() -> None:
    store = IdempotencyStore(InMemoryKeyValue(), "refunds")
    called = False

    async def handler() -> StoredResponse:
        nonlocal called
        called = True
        return await ok()

    with pytest.raises(ServiceError) as error:
        await store.execute(None, "hash-a", handler)

    assert (error.value.status_code, error.value.code) == (400, "IDEMPOTENCY_KEY_REQUIRED")
    assert called is False


async def test_a_request_in_flight_holds_the_key() -> None:
    kv = InMemoryKeyValue()
    pending = json.dumps({"hash": "hash-a", "status": None, "body": {}})
    await kv.set("idem:refunds:k1", pending, 60)
    store = IdempotencyStore(kv, "refunds")

    with pytest.raises(ServiceError) as error:
        await store.execute("k1", "hash-a", ok)

    assert error.value.code == "REQUEST_IN_PROGRESS"


async def test_a_failed_attempt_releases_the_key() -> None:
    store = IdempotencyStore(InMemoryKeyValue(), "refunds")

    async def failing() -> StoredResponse:
        raise ServiceError(409, "NOT_CANCELLABLE", "nope")

    with pytest.raises(ServiceError):
        await store.execute("k1", "hash-a", failing)

    assert await store.execute("k1", "hash-a", ok) == StoredResponse(201, {"id": "RF-0001"})


async def test_unavailable_store_refuses_the_call() -> None:
    kv = InMemoryKeyValue()
    store = IdempotencyStore(kv, "refunds")
    called = False

    async def handler() -> StoredResponse:
        nonlocal called
        called = True
        return await ok()

    kv.available = False
    with pytest.raises(ServiceError) as error:
        await store.execute("k1", "hash-a", handler)

    assert (error.value.status_code, error.value.code) == (503, "IDEMPOTENCY_UNAVAILABLE")
    assert called is False


async def test_without_a_store_the_call_is_refused() -> None:
    called = False

    async def handler() -> StoredResponse:
        nonlocal called
        called = True
        return await ok()

    with pytest.raises(ServiceError) as error:
        await UnavailableIdempotency().execute("k1", "hash-a", handler)

    assert error.value.code == "IDEMPOTENCY_UNAVAILABLE"
    assert called is False


def test_request_hash_ignores_key_order() -> None:
    assert request_hash({"a": 1, "b": [1, 2]}) == request_hash({"b": [1, 2], "a": 1})
    assert request_hash({"a": 1}) != request_hash({"a": 2})
