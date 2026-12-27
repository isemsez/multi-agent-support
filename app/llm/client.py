"""Чат-клиент для эндпоинтов, совместимых с OpenAI: DeepSeek, Ollama, любой другой шлюз."""

from __future__ import annotations

import asyncio
import copy
import random
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, replace
from typing import Any, Self, TypeVar, cast

import httpx2
import openai
from openai import AsyncOpenAI
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from app.config import Settings
from app.llm.ledger import current_ledger, report
from app.llm.pricing import Pricing
from app.llm.structured import structured_call
from app.llm.types import (
    ABANDONED,
    ChatMessage,
    LlmCallRecord,
    LlmClient,
    LlmError,
    LlmRejectedError,
    LlmResult,
    LlmUnavailableError,
    ModelRole,
    ModelSpec,
    StreamChunk,
    Usage,
    default_models,
    estimate_tokens,
    transcript,
)

T = TypeVar("T", bound=BaseModel)

#: Сбои, которые может исправить повтор. Аутентификация,
#: искажённые запросы и неизвестные модели — нет.
RETRYABLE = (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)
#: Ollama игнорирует ключ, но SDK отказывается создавать клиент без него.
OLLAMA_API_KEY = "ollama"
ERROR_LENGTH = 300


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Не больше `attempts` запросов на вызов, все — внутри `budget_seconds`."""

    attempts: int = 3
    first_delay: float = 0.5
    max_delay: float = 4.0
    budget_seconds: float = 15.0


def reported_usage(usage: CompletionUsage | None) -> Usage | None:
    """Токены в том виде, как их сообщил провайдер;
    DeepSeek передаёт счётчики кэша вне стандартных полей."""
    if usage is None:
        return None
    cached = (usage.model_extra or {}).get("prompt_cache_hit_tokens")
    if cached is None and usage.prompt_tokens_details is not None:
        cached = usage.prompt_tokens_details.cached_tokens
    return Usage(
        prompt_tokens=usage.prompt_tokens or 0,
        completion_tokens=usage.completion_tokens or 0,
        cached_prompt_tokens=int(cached or 0),
    )


def elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


class OpenAiCompatibleLlm(LlmClient):
    """Один клиент обслуживает все роли: повторы, учёт и проверки бюджета одинаковы для всех."""

    def __init__(
        self,
        settings: Settings,
        models: Mapping[ModelRole, ModelSpec] | None = None,
        *,
        pricing: Pricing | None = None,
        http_client: httpx2.AsyncClient | None = None,
        retry: RetryPolicy | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._settings = settings
        self._models = dict(models) if models is not None else default_models(settings)
        self._pricing = pricing if pricing is not None else Pricing.load()
        self._http_client = http_client
        self._retry = retry or RetryPolicy()
        self._sleep = sleep
        self._clients: dict[str, AsyncOpenAI] = {}
        # Параметры, на которые модель ответила 400, больше ей не отправляются.
        self._rejected: dict[str, set[str]] = {}

    def model_for(self, role: ModelRole) -> ModelSpec:
        spec = self._models.get(role)
        if spec is None:
            raise LlmRejectedError(f"no model is configured for role {role!r}")
        return spec

    def bound(self, models: Mapping[ModelRole, ModelSpec]) -> Self:
        """Поверхностная копия с другими моделями за указанными ролями. Она разделяет
        соединения и отклонённые моделями параметры и не владеет ничем, что нужно закрывать."""
        clone = copy.copy(self)
        clone._models = {**self._models, **models}
        return clone

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        role: ModelRole,
        prompt_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LlmResult:
        spec = self.model_for(role)
        self._begin()
        deadline = time.monotonic() + self._retry.budget_seconds
        attempt = 0
        while True:
            attempt += 1
            started = time.perf_counter()
            params = self._params(spec, temperature, max_tokens, json_mode=json_mode)
            try:
                response = await self._client(spec).chat.completions.create(
                    model=spec.model,
                    messages=cast(list[ChatCompletionMessageParam], list(messages)),
                    stream=False,
                    **params,
                )
            except openai.OpenAIError as error:
                if isinstance(error, openai.BadRequestError) and self._forget(
                    spec.model, error, params
                ):
                    # Модель отказала параметру, а не запросу.
                    attempt -= 1
                    continue
                failure = await self._after_failure(
                    error, spec=spec, attempt=attempt, deadline=deadline
                )
                if failure is None:
                    continue
                self._report(self._failure_record(spec, role, prompt_id, started, error), messages)
                raise failure from error
            text = (response.choices[0].message.content or "") if response.choices else ""
            usage = reported_usage(response.usage)
            estimated = usage is None
            usage = usage or self._estimated_usage(messages, text)
            finish_reason = response.choices[0].finish_reason if response.choices else None
            cost_usd = self._pricing.cost(
                response.model or spec.model, usage, provider=spec.provider
            )
            result = LlmResult(
                text=text,
                model=response.model or spec.model,
                provider=spec.provider,
                usage=usage,
                latency_ms=elapsed_ms(started),
                cost_usd=cost_usd,
                finish_reason=finish_reason,
                usage_estimated=estimated,
            )
            self._report(
                self._record(spec, role, prompt_id, usage, cost_usd, started), messages, text
            )
            return result

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        role: ModelRole,
        prompt_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamChunk]:
        spec = self.model_for(role)
        self._begin()
        deadline = time.monotonic() + self._retry.budget_seconds
        attempt = 0
        parts: list[str] = []
        usage: Usage | None = None
        started = time.perf_counter()
        try:
            while True:
                attempt += 1
                started = time.perf_counter()
                params = self._params(spec, temperature, max_tokens, json_mode=False, stream=True)
                parts, usage = [], None
                finish_reason: str | None = None
                try:
                    chunks = await self._client(spec).chat.completions.create(
                        model=spec.model,
                        messages=cast(list[ChatCompletionMessageParam], list(messages)),
                        stream=True,
                        **params,
                    )
                    async for chunk in chunks:
                        if chunk.usage is not None:
                            usage = reported_usage(chunk.usage)
                        if chunk.choices:
                            choice = chunk.choices[0]
                            if choice.delta.content:
                                parts.append(choice.delta.content)
                                yield StreamChunk(delta=choice.delta.content)
                            finish_reason = choice.finish_reason or finish_reason
                except openai.OpenAIError as error:
                    if isinstance(error, openai.BadRequestError) and self._forget(
                        spec.model, error, params
                    ):
                        attempt -= 1
                        continue
                    # После первого токена повтор продублировал бы текст, который клиент уже видел.
                    failure = await self._after_failure(
                        error, spec=spec, attempt=attempt, deadline=deadline, can_retry=not parts
                    )
                    if failure is None:
                        continue
                    raise failure from error
                break
            text = "".join(parts)
            estimated = usage is None
            usage = usage or self._estimated_usage(messages, text)
            cost_usd = self._pricing.cost(spec.model, usage, provider=spec.provider)
            self._report(
                self._record(spec, role, prompt_id, usage, cost_usd, started, streamed=True),
                messages,
                text,
            )
            yield StreamChunk(
                usage=usage,
                finish_reason=finish_reason,
                usage_estimated=estimated,
                cost_usd=cost_usd,
            )
        except GeneratorExit:
            # Потребитель перестал читать: токены потрачены, но провайдер ничего не сообщает.
            self._report(
                self._record(
                    spec,
                    role,
                    prompt_id,
                    usage or Usage(),
                    0.0,
                    started,
                    streamed=True,
                    error=ABANDONED,
                ),
                messages,
                "".join(parts),
            )
            raise
        except LlmError as error:
            self._report(
                self._failure_record(spec, role, prompt_id, started, error, streamed=True), messages
            )
            raise

    async def structured(
        self,
        messages: Sequence[ChatMessage],
        schema: type[T],
        *,
        role: ModelRole,
        prompt_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> T:
        return await structured_call(
            self,
            messages,
            schema,
            role=role,
            prompt_id=prompt_id,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def close(self) -> None:
        for client in self._clients.values():
            await client.close()

    def _begin(self) -> None:
        ledger = current_ledger()
        if ledger is not None:
            ledger.begin()

    async def _after_failure(
        self,
        error: Exception,
        *,
        spec: ModelSpec,
        attempt: int,
        deadline: float,
        can_retry: bool = True,
    ) -> LlmError | None:
        """Подождать до следующей попытки и вернуть
        None либо вернуть ошибку, которую нужно бросить."""
        delay = min(self._retry.first_delay * 2 ** (attempt - 1), self._retry.max_delay)
        delay *= random.uniform(0.5, 1.5)
        worth_retrying = (
            isinstance(error, RETRYABLE)
            and can_retry
            and attempt < self._retry.attempts
            and time.monotonic() + delay <= deadline
        )
        if not worth_retrying:
            return self._wrap(error, spec)
        await self._sleep(delay)
        return None

    @staticmethod
    def _wrap(error: Exception, spec: ModelSpec) -> LlmError:
        if isinstance(error, openai.APIStatusError) and not isinstance(error, RETRYABLE):
            return LlmRejectedError(
                f"{spec.model} answered {error.status_code}: {error.message}",
                status_code=error.status_code,
            )
        return LlmUnavailableError(f"{spec.model} is unavailable: {error}")

    def _params(
        self,
        spec: ModelSpec,
        temperature: float | None,
        max_tokens: int | None,
        *,
        json_mode: bool,
        stream: bool = False,
    ) -> dict[str, Any]:
        rejected: Collection[str] = self._rejected.get(spec.model, frozenset())
        params: dict[str, Any] = {}
        if temperature is not None and "temperature" not in rejected:
            params["temperature"] = temperature
        if max_tokens is not None and "max_tokens" not in rejected:
            params["max_tokens"] = max_tokens
        if json_mode and "response_format" not in rejected:
            params["response_format"] = {"type": "json_object"}
        if stream and "stream_options" not in rejected:
            params["stream_options"] = {"include_usage": True}
        return params

    def _forget(self, model: str, error: openai.APIStatusError, params: Mapping[str, Any]) -> bool:
        """Ответ 400 с именем отправленного параметра значит, что модель
        его не поддерживает: параметр убирается и вызов повторяется."""
        message = error.message.lower()
        rejected: list[str] = [name for name in params if name in message]
        if not rejected:
            return False
        self._rejected.setdefault(model, set()).update(rejected)
        return True

    def _client(self, spec: ModelSpec) -> AsyncOpenAI:
        client = self._clients.get(spec.provider)
        if client is None:
            base_url, api_key = self._endpoint(spec.provider)
            client = AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=httpx2.Timeout(self._settings.llm_timeout_seconds, connect=5.0),
                max_retries=0,  # повторы ведёт политика этого класса, а не SDK
                http_client=self._http_client,
            )
            self._clients[spec.provider] = client
        return client

    def _endpoint(self, provider: str) -> tuple[str, str]:
        if provider == "deepseek":
            key = self._settings.llm_api_key
            if key is None or not key.get_secret_value().strip():
                raise LlmUnavailableError(
                    "DEEPSEEK_API_KEY is not set: put the key in the .env file"
                )
            return self._settings.llm_base_url, key.get_secret_value()
        if provider == "ollama":
            return f"{self._settings.ollama_base_url.rstrip('/')}/v1", OLLAMA_API_KEY
        raise LlmRejectedError(f"unknown LLM provider {provider!r}")

    def _report(
        self, record: LlmCallRecord, messages: Sequence[ChatMessage] = (), output_text: str = ""
    ) -> None:
        """Записать вызов в учёт хода вместе с тем, что модель видела и сказала."""
        report(replace(record, input_text=transcript(messages), output_text=output_text))

    def _record(
        self,
        spec: ModelSpec,
        role: ModelRole,
        prompt_id: str | None,
        usage: Usage,
        cost_usd: float,
        started: float,
        *,
        streamed: bool = False,
        error: str | None = None,
    ) -> LlmCallRecord:
        return LlmCallRecord(
            role=role,
            model=spec.model,
            provider=spec.provider,
            prompt_id=prompt_id,
            usage=usage,
            cost_usd=cost_usd,
            latency_ms=elapsed_ms(started),
            streamed=streamed,
            error=error,
        )

    def _failure_record(
        self,
        spec: ModelSpec,
        role: ModelRole,
        prompt_id: str | None,
        started: float,
        error: Exception,
        *,
        streamed: bool = False,
    ) -> LlmCallRecord:
        return self._record(
            spec,
            role,
            prompt_id,
            Usage(),
            0.0,
            started,
            streamed=streamed,
            error=f"{type(error).__name__}: {error}"[:ERROR_LENGTH],
        )

    @staticmethod
    def _estimated_usage(messages: Sequence[ChatMessage], text: str) -> Usage:
        prompt = sum(estimate_tokens(message["content"]) for message in messages)
        return Usage(prompt_tokens=prompt, completion_tokens=estimate_tokens(text))
