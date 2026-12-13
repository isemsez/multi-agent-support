"""The replay cache of the eval runner."""

# ruff: noqa: ASYNC240 -- the tests touch a handful of small files in a temporary directory

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import BaseModel

from app.llm.cache import CachedLlm
from app.llm.fake import FakeLlm, FakeRequest
from app.llm.ledger import call_budget
from app.llm.types import ChatMessage, LlmResult, LlmUnavailableError, ModelSpec, StreamChunk

MESSAGES: list[ChatMessage] = [{"role": "user", "content": "Где мой заказ?"}]


class Decision(BaseModel):
    intent: str


class PricedFake(FakeLlm):
    """The fake with a price, to see that a replay keeps the cost of the recorded call."""

    def _result(self, request: FakeRequest, text: str) -> LlmResult:
        return replace(super()._result(request, text), cost_usd=0.25)


async def test_the_second_identical_call_is_replayed_from_disk(tmp_path: Path) -> None:
    inner = FakeLlm().says("router", "первый ответ")
    cache = CachedLlm(inner, tmp_path / "cache")

    first = await cache.complete(MESSAGES, role="router")
    second = await cache.complete(MESSAGES, role="router")

    assert (first.text, second.text) == ("первый ответ", "первый ответ")
    assert (first.from_cache, second.from_cache) == (False, True)
    assert inner.count("router") == 1
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 1


async def test_a_bound_client_keeps_the_cache_in_front(tmp_path: Path) -> None:
    """An arm moves a model behind a role. Its answers are still recorded — and kept apart."""
    directory = tmp_path / "cache"
    inner = FakeLlm().says("router", "одинаковый текст")
    large = CachedLlm(inner, directory).bound({"router": ModelSpec("fake", "large")})

    first = await large.complete(MESSAGES, role="router")
    second = await large.complete(MESSAGES, role="router")

    assert (first.model, second.from_cache, inner.count("router")) == ("large", True, 1)
    # The same question, with the small model behind the same role, is another request.
    small = await CachedLlm(inner, directory).complete(MESSAGES, role="router")
    assert (small.model, small.from_cache, inner.count("router")) == ("fake-router", False, 2)


async def test_another_run_reads_what_the_previous_one_wrote(tmp_path: Path) -> None:
    await CachedLlm(FakeLlm().says("router", "старый ответ"), tmp_path).complete(
        MESSAGES, role="router"
    )

    result = await CachedLlm(FakeLlm().says("router", "новый ответ"), tmp_path).complete(
        MESSAGES, role="router"
    )

    assert result.text == "старый ответ"
    assert result.from_cache is True


@pytest.mark.parametrize(
    "second",
    [
        {"role": "router", "temperature": 0.3},
        {"role": "router", "max_tokens": 50},
        {"role": "router", "json_mode": True},
        {"role": "answer"},
    ],
)
async def test_another_request_is_not_served_from_the_cache(tmp_path: Path, second: dict) -> None:
    inner = FakeLlm().says("router", "а").says("answer", "б")
    cache = CachedLlm(inner, tmp_path)

    await cache.complete(MESSAGES, role="router")
    await cache.complete(MESSAGES, **second)

    assert len(inner.calls) == 2
    assert len(list(tmp_path.rglob("*.json"))) == 2


async def test_other_messages_are_not_served_from_the_cache(tmp_path: Path) -> None:
    inner = FakeLlm().says("router", "ответ")
    cache = CachedLlm(inner, tmp_path)

    await cache.complete(MESSAGES, role="router")
    await cache.complete([{"role": "user", "content": "Другой вопрос"}], role="router")

    assert inner.count("router") == 2


async def test_structured_calls_are_cached_per_attempt(tmp_path: Path) -> None:
    fake = FakeLlm()
    fake.raw_structured = True
    inner = fake.says("router", "мусор", times=1).says("router", '{"intent": "faq"}')
    cache = CachedLlm(inner, tmp_path)

    first = await cache.structured(MESSAGES, Decision, role="router")
    second = await cache.structured(MESSAGES, Decision, role="router")

    assert (first.intent, second.intent) == ("faq", "faq")
    # Both attempts of the repair loop were recorded, so the replay needs no model at all.
    assert inner.count("router") == 2
    assert len(list(tmp_path.rglob("*.json"))) == 2


async def test_streams_are_recorded_and_replayed(tmp_path: Path) -> None:
    inner = FakeLlm().says("answer", "Заказ будет завтра.")
    cache = CachedLlm(inner, tmp_path)

    first = [chunk async for chunk in cache.stream(MESSAGES, role="answer")]
    second = [chunk async for chunk in cache.stream(MESSAGES, role="answer")]

    assert [chunk.delta for chunk in second] == [chunk.delta for chunk in first]
    assert second[-1].usage == first[-1].usage
    assert second[-1].finish_reason == "stop"
    assert inner.count("answer") == 1


async def test_a_stream_abandoned_early_is_not_recorded(tmp_path: Path) -> None:
    inner = FakeLlm().says("answer", "первое второе третье")
    cache = CachedLlm(inner, tmp_path)

    stream = cache.stream(MESSAGES, role="answer")
    async for _ in stream:
        break
    await stream.aclose()
    [chunk async for chunk in cache.stream(MESSAGES, role="answer")]

    assert inner.count("answer") == 2


async def test_a_replayed_call_keeps_its_cost_and_counts_for_the_turn(tmp_path: Path) -> None:
    inner = PricedFake().says("router", "ответ")
    cache = CachedLlm(inner, tmp_path)

    with call_budget(5) as ledger:
        first = await cache.complete(MESSAGES, role="router", prompt_id="router.classify")
        second = await cache.complete(MESSAGES, role="router", prompt_id="router.classify")

    assert (first.cost_usd, second.cost_usd) == (0.25, 0.25)
    assert len(ledger.records) == 2
    assert ledger.cost_usd == pytest.approx(0.5)
    assert ledger.records[1].prompt_id == "router.classify"


async def test_every_replayed_call_is_counted_once_for_the_cache_and_its_bindings(
    tmp_path: Path,
) -> None:
    """A run reads the counter around a turn: a turn the cache answered took no time of the
    model's. The arm binds its models through other clients — the count must be one for all."""
    directory = tmp_path / "cache"
    cache = CachedLlm(FakeLlm().says("router", "ответ"), directory)
    bound = cache.bound({"router": ModelSpec("fake", "large")})

    await cache.complete(MESSAGES, role="router")
    await bound.complete(MESSAGES, role="router")
    assert cache.replays.hits == 0

    await cache.complete(MESSAGES, role="router")
    await bound.complete(MESSAGES, role="router")
    await bound.complete(MESSAGES, role="router")

    assert bound.replays is cache.replays
    assert cache.replays.hits == 3
    # Another cache over the same directory counts for itself, and reads what this one wrote.
    other = CachedLlm(FakeLlm(), directory)
    assert (await other.complete(MESSAGES, role="router")).from_cache is True
    assert (other.replays.hits, cache.replays.hits) == (1, 3)


async def test_with_the_replay_off_the_model_is_asked_for_what_was_recorded(
    tmp_path: Path,
) -> None:
    """A run that is to measure latency reads nothing from the cache; it still writes."""
    directory = tmp_path / "cache"
    await CachedLlm(FakeLlm().says("router", "старый ответ"), directory).complete(
        MESSAGES, role="router"
    )
    inner = FakeLlm().says("router", "новый ответ")
    fresh = CachedLlm(inner, directory, replay=False)

    first = await fresh.complete(MESSAGES, role="router")
    second = await fresh.complete(MESSAGES, role="router")

    assert (first.text, second.text, first.from_cache) == ("новый ответ", "новый ответ", False)
    assert (inner.count("router"), fresh.replays.hits) == (2, 0)
    assert len(list(directory.rglob("*.json"))) == 1


async def test_a_corrupt_entry_is_a_miss(tmp_path: Path) -> None:
    inner = FakeLlm().says("router", "ответ")
    cache = CachedLlm(inner, tmp_path)
    await cache.complete(MESSAGES, role="router")
    next(tmp_path.rglob("*.json")).write_text("{not json", encoding="utf-8")

    result = await cache.complete(MESSAGES, role="router")

    assert result.from_cache is False
    assert inner.count("router") == 2


async def test_a_failure_is_not_recorded(tmp_path: Path) -> None:
    inner = FakeLlm().fail("router", LlmUnavailableError("down")).says("router", "встал")
    cache = CachedLlm(inner, tmp_path)

    with pytest.raises(LlmUnavailableError):
        await cache.complete(MESSAGES, role="router")
    result = await cache.complete(MESSAGES, role="router")

    assert result.text == "встал"


async def test_the_entry_keeps_the_request_for_inspection(tmp_path: Path) -> None:
    await CachedLlm(FakeLlm().says("router", "ответ"), tmp_path).complete(MESSAGES, role="router")

    entry = json.loads(next(tmp_path.rglob("*.json")).read_text(encoding="utf-8"))

    assert entry["request"]["model"] == "fake-router"
    assert entry["request"]["messages"] == MESSAGES
    assert entry["response"]["text"] == "ответ"


async def test_close_closes_the_inner_client(tmp_path: Path) -> None:
    inner = FakeLlm()
    closed: list[str] = []

    async def close() -> None:
        closed.append("inner")

    inner.close = close  # type: ignore[method-assign]
    await CachedLlm(inner, tmp_path).close()

    assert closed == ["inner"]


async def test_a_replayed_stream_ends_with_the_recorded_usage(tmp_path: Path) -> None:
    cache = CachedLlm(FakeLlm().says("answer", "первое второе"), tmp_path)
    recorded = [chunk async for chunk in cache.stream(MESSAGES, role="answer")]
    chunks: list[StreamChunk] = []

    with call_budget(5) as ledger:
        async for chunk in cache.stream(MESSAGES, role="answer"):
            chunks.append(chunk)

    assert [chunk.delta for chunk in chunks] == [chunk.delta for chunk in recorded]
    assert chunks[-1].usage == recorded[-1].usage
    assert chunks[-1].finish_reason == "stop"
    # The replay still counts as a streamed call of the turn.
    assert [(record.streamed, record.usage) for record in ledger.records] == [
        (True, recorded[-1].usage)
    ]
