"""Общие фикстуры тестов клиента LLM: скриптованный эндпоинт, таблица цен, фабрика клиента."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx2
import pytest

from app.config import Settings, reset_settings
from app.llm.client import OpenAiCompatibleLlm
from app.llm.pricing import ModelPrice, Pricing
from app.llm.types import ChatMessage, ModelRole, ModelSpec

#: Единица каждого вида токенов стоит узнаваемую сумму; 80 рублей составляют доллар.
PRICING = Pricing(
    {"deepseek-flash": ModelPrice(input_cache_hit=1.0, input_cache_miss=10.0, output=100.0)},
    default=ModelPrice(input_cache_hit=1000.0, input_cache_miss=1000.0, output=1000.0),
    rub_per_usd=80.0,
)
FLASH = ModelSpec("deepseek", "deepseek-flash")
MODELS: dict[ModelRole, ModelSpec] = {"router": FLASH, "answer": FLASH}
MESSAGES: list[ChatMessage] = [{"role": "user", "content": "Где мой заказ?"}]


def completion(text: str, *, prompt: int = 0, cached: int = 0, output: int = 0) -> dict[str, Any]:
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": output,
        "total_tokens": prompt + output,
        "prompt_cache_hit_tokens": cached,
        "prompt_cache_miss_tokens": prompt - cached,
    }
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


def chunks(
    deltas: Sequence[str | None],
    *,
    prompt: int = 0,
    cached: int = 0,
    output: int = 0,
    usage: bool = True,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "deepseek-flash",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": delta},
                    "finish_reason": "stop" if index == len(deltas) - 1 else None,
                }
            ],
        }
        for index, delta in enumerate(deltas)
    ]
    if usage:
        events.append(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "deepseek-flash",
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt,
                    "completion_tokens": output,
                    "total_tokens": prompt + output,
                    "prompt_cache_hit_tokens": cached,
                    "prompt_cache_miss_tokens": prompt - cached,
                },
            }
        )
    return events


def failure(status: int, message: str) -> httpx2.Response:
    return httpx2.Response(
        status, json={"error": {"message": message, "type": "invalid_request_error"}}
    )


def event_data(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()


@dataclass
class FakeEndpoint:
    """Отвечает на запросы по порядку и запоминает каждый запрос."""

    answers: deque[httpx2.Response | dict[str, Any] | list[dict[str, Any]]] = field(
        default_factory=deque
    )
    requests: list[dict[str, Any]] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)

    def then(self, *answers: httpx2.Response | dict[str, Any] | list[dict[str, Any]]) -> None:
        self.answers.extend(answers)

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body: dict[str, Any] = json.loads(request.content)
        self.requests.append(body)
        self.urls.append(str(request.url))
        answer = self.answers.popleft()
        if isinstance(answer, httpx2.Response):
            return answer
        if isinstance(answer, list):
            content = b"".join(event_data(event) for event in answer) + b"data: [DONE]\n\n"
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, content=content
            )
        return httpx2.Response(200, json=answer)


class BrokenStream(httpx2.AsyncByteStream):
    """События SSE, обрывающиеся после первого события, как при разорванном соединении."""

    def __init__(self, event: dict[str, Any]) -> None:
        self._event = event

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield event_data(self._event)
        raise httpx2.ReadError("connection reset")


class BrokenTransport(httpx2.AsyncBaseTransport):
    def __init__(self, event: dict[str, Any]) -> None:
        self._event = event

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, stream=BrokenStream(self._event)
        )


class TimeoutTransport(httpx2.AsyncBaseTransport):
    """Падает с исключением тайм-аута HTTP-библиотеки.

    Следить за тайм-аутом — дело собственных транспортов библиотеки. Самодельный
    транспорт отвечает из памяти, поэтому исключение возбуждается напрямую.
    """

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("timed out")


@pytest.fixture
def settings() -> Settings:
    reset_settings()
    return Settings(_env_file=None, environment="test", llm_api_key="test-key")


@pytest.fixture
def endpoint() -> FakeEndpoint:
    return FakeEndpoint()


@pytest.fixture
def sleeps() -> list[float]:
    return []


MakeLlm = Callable[..., OpenAiCompatibleLlm]


@pytest.fixture
async def make_llm(
    settings: Settings, endpoint: FakeEndpoint, sleeps: list[float]
) -> AsyncIterator[MakeLlm]:
    """Клиент на скриптованном эндпоинте. Паузы записываются, а не выдерживаются: ничто не ждёт."""
    created: list[OpenAiCompatibleLlm] = []

    async def sleep(delay: float) -> None:
        sleeps.append(delay)

    def make(
        models: Mapping[ModelRole, ModelSpec] | None = None, **overrides: Any
    ) -> OpenAiCompatibleLlm:
        options: dict[str, Any] = {
            "pricing": PRICING,
            "http_client": httpx2.AsyncClient(transport=httpx2.MockTransport(endpoint)),
            "sleep": sleep,
        }
        llm = OpenAiCompatibleLlm(settings, models or MODELS, **{**options, **overrides})
        created.append(llm)
        return llm

    yield make
    for llm in created:
        await llm.close()
