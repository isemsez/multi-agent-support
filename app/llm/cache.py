"""Кэш повторов для оценок: повторный прогон ничего не стоит и ничего не меняет.

Повторённый вызов не занимает времени и приукрасил бы задержку хода, в который
он вошёл. Кэш считает свои ответы, а прогон исключает такие ходы из задержки.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from app.llm.ledger import report
from app.llm.structured import structured_call
from app.llm.types import (
    ChatMessage,
    LlmCallRecord,
    LlmClient,
    LlmResult,
    ModelRole,
    ModelSpec,
    StreamChunk,
    Usage,
    stream_tokens,
)

T = TypeVar("T", bound=BaseModel)


@dataclass
class Replays:
    """Сколько вызовов кэш ответил сам. Счётчик один на кэш и на каждую его привязку,
    чтобы прогон мог прочитать его вокруг хода и узнать, какие вызовы не дошли до модели."""

    hits: int = 0


class CachedLlm(LlmClient):
    """Каждый ответ записывается под ключом своего запроса и повторяется при следующем попадании."""

    def __init__(
        self,
        inner: LlmClient,
        directory: Path,
        *,
        replay: bool = True,
        replays: Replays | None = None,
    ) -> None:
        self._inner = inner
        self._directory = directory
        #: Выключено: ничего не читается, но всё по-прежнему записывается
        #: — для прогона, где все ответы должны быть свежими. Повторённый
        #: вызов стоит столько, сколько стоил; времени не занимает вовсе.
        self._replay = replay
        self.replays = replays if replays is not None else Replays()

    @property
    def reads_cache(self) -> bool:
        """Повторяется ли записанный ответ, или модель спрашивают о каждом вызове."""
        return self._replay

    def model_for(self, role: ModelRole) -> ModelSpec:
        return self._inner.model_for(role)

    def bound(self, models: Mapping[ModelRole, ModelSpec]) -> CachedLlm:
        """Кэш остаётся впереди, какие бы модели ни стояли за ролями. Ключ запроса
        хранит свою модель, поэтому руке повторяется только то, что ответили той же руке."""
        return CachedLlm(
            self._inner.bound(models), self._directory, replay=self._replay, replays=self.replays
        )

    async def _entry(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Что было записано для запроса, если этот
        клиент не спрашивает модель при каждом вызове."""
        if not self._replay:
            return None
        entry = await asyncio.to_thread(_read, self._path(request))
        if entry is not None:
            self.replays.hits += 1
        return entry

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
        spec = self._inner.model_for(role)
        request = _request(
            spec, messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode
        )
        entry = await self._entry(request)
        if entry is not None:
            return _replay(entry, spec, role=role, prompt_id=prompt_id)
        result = await self._inner.complete(
            messages,
            role=role,
            prompt_id=prompt_id,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        await asyncio.to_thread(_write, self._path(request), request, _store(result))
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
        spec = self._inner.model_for(role)
        request = _request(
            spec, messages, temperature=temperature, max_tokens=max_tokens, stream=True
        )
        entry = await self._entry(request)
        if entry is not None:
            stored = entry["response"]
            for token in stream_tokens(stored["text"]):
                yield StreamChunk(delta=token)
            usage = Usage(**stored["usage"])
            yield StreamChunk(
                usage=usage,
                finish_reason=stored["finish_reason"],
                usage_estimated=stored["usage_estimated"],
                cost_usd=stored["cost_usd"],
            )
            _replay(entry, spec, role=role, prompt_id=prompt_id, streamed=True)
            return
        text = ""
        async for chunk in self._inner.stream(
            messages,
            role=role,
            prompt_id=prompt_id,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            # Повторять стоит только завершённый поток, и он приходит вместе со своим usage.
            if chunk.usage is not None and not chunk.delta:
                stored = {
                    "text": text,
                    "usage": _usage(chunk.usage),
                    "finish_reason": chunk.finish_reason,
                    "usage_estimated": chunk.usage_estimated,
                    "cost_usd": chunk.cost_usd,
                }
                await asyncio.to_thread(_write, self._path(request), request, stored)
            text += chunk.delta
            yield chunk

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
        close = getattr(self._inner, "close", None)
        if close is not None:
            await close()

    def _path(self, request: dict[str, Any]) -> Path:
        canonical = json.dumps(request, ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return self._directory / digest[:2] / f"{digest}.json"


def _request(
    spec: ModelSpec,
    messages: Sequence[ChatMessage],
    *,
    temperature: float | None,
    max_tokens: int | None,
    json_mode: bool = False,
    stream: bool = False,
) -> dict[str, Any]:
    return {
        "provider": spec.provider,
        "model": spec.model,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "json_mode": json_mode,
        "stream": stream,
    }


def _usage(usage: Usage) -> dict[str, int]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "cached_prompt_tokens": usage.cached_prompt_tokens,
    }


def _store(result: LlmResult) -> dict[str, Any]:
    return {
        "text": result.text,
        "usage": _usage(result.usage),
        "finish_reason": result.finish_reason,
        "usage_estimated": result.usage_estimated,
        "cost_usd": result.cost_usd,
    }


def _replay(
    entry: dict[str, Any],
    spec: ModelSpec,
    *,
    role: ModelRole,
    prompt_id: str | None,
    streamed: bool = False,
) -> LlmResult:
    stored = entry["response"]
    usage = Usage(**stored["usage"])
    # Повторённый вызов всё равно учитывается в ходу по той цене, которая была при записи.
    report(
        LlmCallRecord(
            role=role,
            model=spec.model,
            provider=spec.provider,
            prompt_id=prompt_id,
            usage=usage,
            cost_usd=stored["cost_usd"],
            latency_ms=0,
            streamed=streamed,
        )
    )
    return LlmResult(
        text=stored["text"],
        model=entry["request"]["model"],
        provider=spec.provider,
        usage=usage,
        latency_ms=0,
        cost_usd=stored["cost_usd"],
        finish_reason=stored["finish_reason"],
        usage_estimated=stored["usage_estimated"],
        from_cache=True,
    )


def _read(path: Path) -> dict[str, Any] | None:
    try:
        entry: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # Отсутствующая или повреждённая запись — это промах.
        return None
    return entry


def _write(path: Path, request: dict[str, Any], response: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"request": request, "response": response}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    os.replace(temporary, path)
