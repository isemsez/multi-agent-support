"""Shared types of the LLM layer: messages, usage, model roles and the client protocol."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, Self, TypedDict, TypeVar

from pydantic import BaseModel

from app.config import Settings

ChatRole = Literal["system", "user", "assistant"]

#: A role picks the model, so variants and experiments swap models without touching the agents.
ModelRole = Literal["router", "slot", "groundedness", "answer", "judge", "summary"]


class ChatMessage(TypedDict):
    role: ChatRole
    content: str


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """The endpoint family and the model name behind a role."""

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
    #: The provider reported no usage, so the tokens were estimated from the text length.
    usage_estimated: bool = False
    #: Served by the replay cache of the eval runner, not by the model.
    from_cache: bool = False


@dataclass(frozen=True, slots=True)
class StreamChunk:
    delta: str = ""
    usage: Usage | None = None
    finish_reason: str | None = None
    usage_estimated: bool = False
    #: Set on the final chunk together with the usage.
    cost_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class LlmCallRecord:
    """One model call as turn statistics and the call budget see it."""

    role: ModelRole
    model: str
    provider: str
    prompt_id: str | None
    usage: Usage
    cost_usd: float
    latency_ms: int
    streamed: bool = False
    error: str | None = None
    #: What the model saw and said. Only the trace gets them, redacted; statistics never do.
    input_text: str = ""
    output_text: str = ""


class LlmError(Exception):
    """The model produced no usable answer; the orchestrator falls back."""


class LlmUnavailableError(LlmError):
    """Timeout, connection failure or exhausted retries on 429/5xx."""


class LlmRejectedError(LlmError):
    """The endpoint refused the request itself: bad request, authentication, unknown model."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LlmBudgetError(LlmError):
    """The per-turn limit on model calls is reached."""


T = TypeVar("T", bound=BaseModel)


class LlmClient(Protocol):
    def model_for(self, role: ModelRole) -> ModelSpec: ...

    def bound(self, models: Mapping[ModelRole, ModelSpec]) -> Self:
        """The same client with other models behind these roles; the rest stays as it is.

        A variant names models per role. What is bound owns nothing that has to be closed.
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


# Russian prose runs at about three characters per token.
# Used only when a provider reports no usage.
CHARS_PER_TOKEN = 3


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / CHARS_PER_TOKEN)) if text else 0


#: Mark on the record of a stream the consumer stopped reading.
ABANDONED = "stream abandoned by the consumer"

_TOKEN = re.compile(r"\S+\s*")


def stream_tokens(text: str) -> list[str]:
    """Word-sized pieces: how a fake or a replayed answer is split into stream chunks."""
    return _TOKEN.findall(text)


def transcript(messages: Sequence[ChatMessage]) -> str:
    """What a model was sent, one line per message: the form the trace shows it in."""
    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def user_text(messages: Sequence[ChatMessage]) -> str:
    """Everything the customer said, joined: the text keyword rules and logs match against."""
    return "\n".join(message["content"] for message in messages if message["role"] == "user")


#: What a variant may call a model by. A name points at the settings, so an id is written once.
ModelAlias = Literal["small", "large", "local"]


def model_aliases(settings: Settings) -> dict[str, ModelSpec]:
    small = ModelSpec("deepseek", settings.model_small)
    large = ModelSpec("deepseek", settings.model_large)
    aliases: dict[str, ModelSpec] = {"small": small, "large": large}
    # Without a local model there is no such name to call a model by.
    if settings.local_small_model:
        aliases["local"] = ModelSpec("ollama", settings.local_small_model)
    return aliases


def default_models(
    settings: Settings, *, router: ModelSpec | None = None
) -> dict[ModelRole, ModelSpec]:
    """Cheap models classify and check, the strong model answers and judges."""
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
