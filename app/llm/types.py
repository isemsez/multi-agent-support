"""Общие типы слоя LLM: сообщения, usage, роли моделей и протокол клиента."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, Self, TypedDict, TypeVar

from pydantic import BaseModel

from app.config import Settings

ChatRole = Literal["system", "user", "assistant"]

#: Роль выбирает модель, поэтому варианты и эксперименты подменяют модели, не трогая агентов.
ModelRole = Literal["router", "slot", "groundedness", "answer", "judge", "summary"]


class ChatMessage(TypedDict):
    role: ChatRole
    content: str


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Семейство эндпоинтов и имя модели за ролью."""

    provider: str
    model: str


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0

    @property
    def cache_miss_tokens(self) -> int:
        return max(self.prompt_tokens - self.cached_prompt_tokens, 0)

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.cached_prompt_tokens + other.cached_prompt_tokens,
        )


@dataclass(frozen=True, slots=True)
class LlmResult:
    text: str
    model: str
    provider: str
    usage: Usage
    latency_ms: int
    cost_usd: float
    finish_reason: str | None = None
    #: Провайдер не сообщил usage, поэтому токены оценены по длине текста.
    usage_estimated: bool = False
    #: Ответ обслужен кэшем повторов стенда, а не моделью.
    from_cache: bool = False


@dataclass(frozen=True, slots=True)
class StreamChunk:
    delta: str = ""
    usage: Usage | None = None
    finish_reason: str | None = None
    usage_estimated: bool = False
    #: Ставится на последнем куске вместе с usage.
    cost_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class LlmCallRecord:
    """Один вызов модели, как его видят статистика ходов и бюджет вызовов."""

    role: ModelRole
    model: str
    provider: str
    prompt_id: str | None
    usage: Usage
    cost_usd: float
    latency_ms: int
    streamed: bool = False
    error: str | None = None
    #: Что модель видела и говорила. Это получает только
    #: трейс, в маскированном виде; статистика — никогда.
    input_text: str = ""
    output_text: str = ""


class LlmError(Exception):
    """Модель не дала пригодного ответа; оркестратор переходит к запасному пути."""


class LlmUnavailableError(LlmError):
    """Тайм-аут, неудача соединения или исчерпанные повторы при 429/5xx."""


class LlmRejectedError(LlmError):
    """Эндпоинт отказал самому запросу: плохой запрос, аутентификация, неизвестная модель."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LlmBudgetError(LlmError):
    """Достигнут лимит вызовов модели на один ход."""


T = TypeVar("T", bound=BaseModel)


class LlmClient(Protocol):
    def model_for(self, role: ModelRole) -> ModelSpec: ...

    def bound(self, models: Mapping[ModelRole, ModelSpec]) -> Self:
        """Тот же клиент с другими моделями за этими ролями; остальное остаётся как было.

        Вариант называет модели по ролям. Привязанное не владеет ничем, что нужно закрывать.
        """
        ...

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        role: ModelRole,
        prompt_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LlmResult: ...

    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        role: ModelRole,
        prompt_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamChunk]: ...

    async def structured(
        self,
        messages: Sequence[ChatMessage],
        schema: type[T],
        *,
        role: ModelRole,
        prompt_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> T: ...


# Русский текст идёт примерно по три символа на токен.
# Используется, только когда провайдер не сообщил usage.
CHARS_PER_TOKEN = 3


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / CHARS_PER_TOKEN)) if text else 0


#: Пометка на записи о потоке, который потребитель перестал читать.
ABANDONED = "stream abandoned by the consumer"

_TOKEN = re.compile(r"\S+\s*")


def stream_tokens(text: str) -> list[str]:
    """Куски размером со слово: так подставная модель
    или повторённый ответ режется на куски потока."""
    return _TOKEN.findall(text)


def transcript(messages: Sequence[ChatMessage]) -> str:
    """Что было отправлено модели, по строке на сообщение: в таком виде это показывает трейс."""
    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def user_text(messages: Sequence[ChatMessage]) -> str:
    """Всё, что сказал клиент, соединённое вместе: по этому
    тексту сопоставляются правила по ключевым словам и логи."""
    return "\n".join(message["content"] for message in messages if message["role"] == "user")


#: Чем вариант может называть модель. Имя указывает на
#: настройки, поэтому идентификатор пишется один раз.
ModelAlias = Literal["small", "large", "local"]


def model_aliases(settings: Settings) -> dict[str, ModelSpec]:
    small = ModelSpec("deepseek", settings.model_small)
    large = ModelSpec("deepseek", settings.model_large)
    aliases: dict[str, ModelSpec] = {"small": small, "large": large}
    # Без локальной модели такого имени вызывать нечего.
    if settings.local_small_model:
        aliases["local"] = ModelSpec("ollama", settings.local_small_model)
    return aliases


def default_models(
    settings: Settings, *, router: ModelSpec | None = None
) -> dict[ModelRole, ModelSpec]:
    """Дешёвые модели классифицируют и проверяют, сильная отвечает и судит."""
    small = ModelSpec("deepseek", settings.model_small)
    large = ModelSpec("deepseek", settings.model_large)
    models: dict[ModelRole, ModelSpec] = {
        "router": small,
        "slot": small,
        "groundedness": small,
        "summary": small,
        "answer": large,
        "judge": large,
    }
    if router is not None:
        models["router"] = router
    return models
