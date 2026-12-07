"""The OpenAI-compatible client on a scripted endpoint: accounting, retries, streams, limits."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal

import httpx2
import pytest
from pydantic import BaseModel, Field

from app.config import Settings
from app.llm.client import RetryPolicy
from app.llm.ledger import call_budget
from app.llm.structured import StructuredOutputError
from app.llm.types import (
    LlmBudgetError,
    LlmCallRecord,
    LlmRejectedError,
    LlmResult,
    LlmUnavailableError,
    ModelSpec,
    StreamChunk,
    Usage,
    estimate_tokens,
)
from tests.unit.llm.conftest import (
    BrokenTransport,
    FakeEndpoint,
    MakeLlm,
    TimeoutTransport,
    chunks,
    completion,
    failure,
)

MESSAGES = [{"role": "user", "content": "Где мой заказ?"}]


class Decision(BaseModel):
    intent: Literal["refund", "order_status", "faq"]
    confidence: float = Field(ge=0, le=1)


async def collect(stream: AsyncIterator[StreamChunk]) -> list[StreamChunk]:
    return [chunk async for chunk in stream]


async def test_complete_returns_text_usage_and_price(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(completion("Заказ передан в доставку", prompt=1000, cached=400, output=20))

    result = await make_llm().complete(MESSAGES, role="router", prompt_id="router.classify")

    assert result.text == "Заказ передан в доставку"
    assert (result.model, result.provider, result.finish_reason) == (
        "deepseek-flash",
        "deepseek",
        "stop",
    )
    assert result.usage == Usage(prompt_tokens=1000, completion_tokens=20, cached_prompt_tokens=400)
    assert result.cost_usd == pytest.approx((400 * 1 + 600 * 10 + 20 * 100) / 1_000_000)
    assert result.usage_estimated is False
    request = endpoint.requests[0]
    assert request["model"] == "deepseek-flash"
    assert request["messages"] == MESSAGES
    assert request["stream"] is False
    # Parameters the caller did not ask for are not sent.
    assert "temperature" not in request
    assert "max_tokens" not in request
    assert "response_format" not in request


async def test_request_carries_the_parameters_given(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(completion("ok"))

    await make_llm().complete(
        MESSAGES, role="router", temperature=0.2, max_tokens=64, json_mode=True
    )

    request = endpoint.requests[0]
    assert request["temperature"] == 0.2
    assert request["max_tokens"] == 64
    assert request["response_format"] == {"type": "json_object"}


async def test_a_model_missing_from_the_price_table_gets_the_default_price(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    answer = completion("ok", prompt=1000, output=100)
    answer["model"] = "brand-new-model"
    endpoint.then(answer)
    models = {"router": ModelSpec("deepseek", "brand-new-model")}

    result = await make_llm(models=models).complete(MESSAGES, role="router")

    # The endpoint reports the model under its own name, and that name sets the price.
    assert result.model == "brand-new-model"
    assert result.cost_usd == pytest.approx((1000 + 100) * 1000 / 1_000_000)


async def test_missing_usage_is_estimated_from_the_text(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    answer = completion("Короткий ответ")
    del answer["usage"]
    endpoint.then(answer)

    result = await make_llm().complete(MESSAGES, role="router")

    assert result.usage_estimated is True
    assert result.usage == Usage(
        prompt_tokens=estimate_tokens(MESSAGES[0]["content"]),
        completion_tokens=estimate_tokens("Короткий ответ"),
    )


async def test_transient_failures_are_retried_with_growing_delays(
    make_llm: MakeLlm, endpoint: FakeEndpoint, sleeps: list[float]
) -> None:
    endpoint.then(failure(503, "overloaded"), failure(429, "slow down"), completion("ok"))

    result = await make_llm().complete(MESSAGES, role="router")

    assert result.text == "ok"
    assert len(endpoint.requests) == 3
    assert len(sleeps) == 2
    assert 0.25 <= sleeps[0] <= 0.75
    assert 0.5 <= sleeps[1] <= 1.5


async def test_retries_stop_at_the_attempt_limit(
    make_llm: MakeLlm, endpoint: FakeEndpoint, sleeps: list[float]
) -> None:
    endpoint.then(*(failure(503, "down") for _ in range(5)))

    with pytest.raises(LlmUnavailableError, match="unavailable"):
        await make_llm().complete(MESSAGES, role="router")

    assert len(endpoint.requests) == 3
    assert len(sleeps) == 2


async def test_retries_stop_when_the_time_budget_is_spent(
    make_llm: MakeLlm, endpoint: FakeEndpoint, sleeps: list[float]
) -> None:
    endpoint.then(failure(503, "down"), completion("ok"))
    # Every delay of the first retry is at least half a second; the budget is shorter.
    llm = make_llm(retry=RetryPolicy(attempts=3, first_delay=1.0, budget_seconds=0.4))

    with pytest.raises(LlmUnavailableError):
        await llm.complete(MESSAGES, role="router")

    assert len(endpoint.requests) == 1
    assert sleeps == []


@pytest.mark.parametrize("status", [400, 401, 402, 404, 422])
async def test_a_rejected_request_is_not_retried(
    make_llm: MakeLlm, endpoint: FakeEndpoint, sleeps: list[float], status: int
) -> None:
    endpoint.then(failure(status, "nope"))

    with pytest.raises(LlmRejectedError) as error:
        await make_llm().complete(MESSAGES, role="router")

    assert error.value.status_code == status
    assert len(endpoint.requests) == 1
    assert sleeps == []


async def test_a_missing_key_is_reported_before_any_request(
    settings: Settings, make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    settings.llm_api_key = None

    with pytest.raises(LlmUnavailableError, match="DEEPSEEK_API_KEY"):
        await make_llm().complete(MESSAGES, role="router")

    assert endpoint.requests == []


async def test_an_unconfigured_role_is_a_rejected_request(make_llm: MakeLlm) -> None:
    with pytest.raises(LlmRejectedError, match="judge"):
        await make_llm().complete(MESSAGES, role="judge")


async def test_a_parameter_the_model_rejects_is_never_sent_again(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(
        failure(400, "response_format is not supported for this model"),
        completion('{"intent": "faq", "confidence": 0.5}'),
        completion('{"intent": "faq", "confidence": 0.5}'),
    )
    llm = make_llm()

    for _ in range(2):
        await llm.structured(MESSAGES, Decision, role="router")

    assert ["response_format" in request for request in endpoint.requests] == [
        True,
        False,
        False,
    ]


async def test_a_rejected_parameter_is_counted_as_no_attempt(
    make_llm: MakeLlm, endpoint: FakeEndpoint, sleeps: list[float]
) -> None:
    endpoint.then(failure(400, "max_tokens is not supported"), completion("ok"))
    llm = make_llm(retry=RetryPolicy(attempts=1))

    result = await llm.complete(MESSAGES, role="router", max_tokens=50)

    assert result.text == "ok"
    assert "max_tokens" not in endpoint.requests[1]
    assert sleeps == []


async def test_ollama_models_use_the_local_endpoint_and_cost_nothing(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(completion("ok", prompt=1000, output=100))
    models = {"router": ModelSpec("ollama", "qwen3:4b")}

    result = await make_llm(models=models).complete(MESSAGES, role="router")

    assert endpoint.urls == ["http://localhost:11434/v1/chat/completions"]
    assert endpoint.requests[0]["model"] == "qwen3:4b"
    assert result.cost_usd == 0.0


async def test_timeouts_are_retried_and_end_in_an_unavailable_error(
    make_llm: MakeLlm, sleeps: list[float]
) -> None:
    async with httpx2.AsyncClient(transport=TimeoutTransport()) as http:
        llm = make_llm(http_client=http)

        with pytest.raises(LlmUnavailableError):
            await llm.complete(MESSAGES, role="router")

    assert len(sleeps) == 2


async def test_every_call_reaches_the_ledger_of_the_turn_with_what_the_model_saw(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(completion("ok", prompt=100, output=10), failure(500, "boom"))
    seen: list[LlmCallRecord] = []
    llm = make_llm(retry=RetryPolicy(attempts=1))

    with call_budget(5, on_call=seen.append):
        await llm.complete(MESSAGES, role="router", prompt_id="router.classify")
        with pytest.raises(LlmUnavailableError):
            await llm.complete(MESSAGES, role="router")

    assert [(record.role, record.prompt_id) for record in seen] == [
        ("router", "router.classify"),
        ("router", None),
    ]
    assert seen[0].error is None
    # One line per message, as the trace shows the prompt; and the answer as it came.
    assert seen[0].input_text == "user: Где мой заказ?"
    assert seen[0].output_text == "ok"
    assert seen[1].error is not None
    assert seen[1].error.startswith("InternalServerError")
    assert "boom" in seen[1].error


async def test_the_turn_limit_refuses_a_call_before_it_is_made(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(completion("ok", prompt=100, output=10), completion("ok", prompt=100, output=10))
    llm = make_llm()

    with call_budget(2) as ledger:
        await llm.complete(MESSAGES, role="router")
        await llm.complete(MESSAGES, role="router")
        with pytest.raises(LlmBudgetError):
            await llm.complete(MESSAGES, role="router")

    assert len(endpoint.requests) == 2
    assert ledger.started == 2
    # 100 prompt tokens at 10 and 10 completion tokens at 100, per million.
    assert [record.cost_usd for record in ledger.records] == [pytest.approx(0.002)] * 2


async def test_stream_yields_deltas_then_usage(make_llm: MakeLlm, endpoint: FakeEndpoint) -> None:
    endpoint.then(chunks(["Заказ ", "в пути", None], prompt=100, cached=50, output=5))

    events = await collect(make_llm().stream(MESSAGES, role="answer"))

    # Deltas first; the last chunk carries the accounting and no text.
    assert [chunk.delta for chunk in events] == ["Заказ ", "в пути", ""]
    final = events[-1]
    assert final.usage == Usage(prompt_tokens=100, completion_tokens=5, cached_prompt_tokens=50)
    assert final.finish_reason == "stop"
    assert final.cost_usd == pytest.approx((50 + 50 * 10 + 5 * 100) / 1_000_000)
    request = endpoint.requests[0]
    assert request["stream"] is True
    assert request["stream_options"] == {"include_usage": True}


async def test_a_stream_without_usage_estimates_its_tokens(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(chunks(["Заказ ", "в пути"], usage=False))

    events = await collect(make_llm().stream(MESSAGES, role="answer"))

    assert events[-1].usage_estimated is True
    assert events[-1].usage is not None
    assert events[-1].usage.completion_tokens == estimate_tokens("Заказ в пути")


async def test_a_stream_failure_before_the_first_token_is_retried(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(failure(503, "down"), chunks(["Привет"]))

    events = await collect(make_llm().stream(MESSAGES, role="answer"))

    assert "".join(chunk.delta for chunk in events) == "Привет"
    assert len(endpoint.requests) == 2


async def test_a_stream_is_not_retried_once_text_was_shown(make_llm: MakeLlm) -> None:
    async with httpx2.AsyncClient(transport=BrokenTransport(chunks(["Привет"])[0])) as http:
        events: list[StreamChunk] = []
        with pytest.raises(LlmUnavailableError):
            async for chunk in make_llm(http_client=http).stream(MESSAGES, role="answer"):
                events.append(chunk)

    # A retry would repeat text the customer has already read.
    assert [chunk.delta for chunk in events] == ["Привет"]


async def test_a_rejected_stream_option_is_dropped_for_good(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(failure(400, "stream_options is not supported"), chunks(["ok"]), chunks(["ok"]))
    llm = make_llm()

    for _ in range(2):
        events = await collect(llm.stream(MESSAGES, role="answer"))
        assert "".join(chunk.delta for chunk in events) == "ok"

    assert len(endpoint.requests) == 3
    assert [request.get("stream_options") for request in endpoint.requests] == [
        {"include_usage": True},
        None,
        None,
    ]


async def test_a_stream_abandoned_by_the_consumer_is_recorded(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(chunks(["первое", "второе", "третье"], prompt=100, output=10))
    llm = make_llm()

    with call_budget(5) as ledger:
        stream = llm.stream(MESSAGES, role="answer")
        async for chunk in stream:
            if chunk.delta:
                break
        await stream.aclose()

    assert len(ledger.records) == 1
    assert ledger.records[0].streamed is True
    assert ledger.records[0].error is not None


async def test_structured_parses_fenced_json_and_marks_the_request(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(completion('```json\n{"intent": "refund", "confidence": 0.9}\n```'))

    decision = await make_llm().structured(
        MESSAGES, Decision, role="router", prompt_id="router.classify"
    )

    assert decision == Decision(intent="refund", confidence=0.9)
    request = endpoint.requests[0]
    assert request["response_format"] == {"type": "json_object"}
    # Classification must be reproducible: the temperature is pinned to zero.
    assert request["temperature"] == 0.0
    assert request["messages"][0]["content"].startswith("Ответь одним валидным JSON")


async def test_structured_repairs_an_invalid_answer_once(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(
        completion('{"intent": "complaint", "confidence": 0.9}'),
        completion('{"intent": "faq", "confidence": 0.8}'),
    )

    decision = await make_llm().structured(MESSAGES, Decision, role="router")

    assert decision.intent == "faq"
    assert len(endpoint.requests) == 2
    bad_answer, complaint = endpoint.requests[1]["messages"][-2:]
    assert bad_answer["role"] == "assistant"
    assert complaint["role"] == "user"


async def test_structured_gives_up_after_the_repair(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(completion("not json"), completion("still not json"))

    with pytest.raises(StructuredOutputError) as error:
        await make_llm().structured(MESSAGES, Decision, role="router")

    assert error.value.raw == "still not json"
    assert len(endpoint.requests) == 2


async def test_the_same_client_serves_both_modes(make_llm: MakeLlm, endpoint: FakeEndpoint) -> None:
    endpoint.then(completion("ok"), chunks(["ok"]))
    llm = make_llm()

    result: LlmResult = await llm.complete(MESSAGES, role="router")
    await collect(llm.stream(MESSAGES, role="router"))

    assert result.text == "ok"
    assert len(endpoint.requests) == 2
    assert all(url.endswith("/chat/completions") for url in endpoint.urls)
