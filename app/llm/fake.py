"""A scripted stand-in for the model: deterministic answers for tests and offline demos."""

from __future__ import annotations

import copy
import json
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Self, TypeVar

from pydantic import BaseModel

from app.llm.ledger import current_ledger, report
from app.llm.structured import extract_json, structured_call
from app.llm.types import (
    ABANDONED,
    ChatMessage,
    LlmCallRecord,
    LlmClient,
    LlmResult,
    LlmUnavailableError,
    ModelRole,
    ModelSpec,
    StreamChunk,
    Usage,
    estimate_tokens,
    stream_tokens,
    transcript,
    user_text,
)

T = TypeVar("T", bound=BaseModel)


class FakeLlmUnscripted(AssertionError):
    """A test reached a model call nobody scripted: never mistaken for a model failure."""


@dataclass(frozen=True, slots=True)
class FakeRequest:
    """What the fake sees of a call."""

    role: ModelRole
    prompt_id: str | None
    messages: tuple[ChatMessage, ...]
    #: Every user turn joined; keyword rules match against it.
    text: str
    schema_name: str
    json_mode: bool


Matcher = Callable[[str], bool]
#: Receives the request and answers with text, a JSON-ready object or a model instance.
Responder = Callable[[FakeRequest], Any]
Answer = str | dict[str, Any] | BaseModel


@dataclass(slots=True)
class _Rule:
    matches: Matcher
    respond: Responder
    #: None means the rule never runs out.
    remaining: int | None
    hits: int = 0


class FakeLlm(LlmClient):
    """Answers from scripts registered per role. An unscripted call fails the test loudly."""

    provider = "fake"

    def __init__(self, *, latency_ms: int = 0) -> None:
        self.latency_ms = latency_ms
        #: When set, `structured` goes through the real repair loop over `complete` in JSON mode.
        self.raw_structured = False
        self.calls: list[LlmCallRecord] = []
        self.requests: list[FakeRequest] = []
        self._rules: dict[str, list[_Rule]] = {}
        self._failures: dict[str, deque[Exception]] = {}
        self._stream_breaks: dict[str, deque[int]] = {}
        self._models: dict[ModelRole, ModelSpec] = {}

    def on(
        self,
        role: ModelRole,
        answer: Responder | Answer,
        *,
        when: str | Sequence[str] | Matcher | None = None,
        times: int | None = None,
    ) -> Self:
        """The next call with this role whose user text matches `when` gets this answer."""
        rule = _Rule(_matcher(when), answer if callable(answer) else _constant(answer), times)
        self._rules.setdefault(role, []).append(rule)
        return self

    def says(self, role: ModelRole, text: str, **options: Any) -> Self:
        return self.on(role, text, **options)

    def decides(self, role: ModelRole, decision: dict[str, Any], **options: Any) -> Self:
        return self.on(role, decision, **options)

    def fail(self, role: ModelRole, error: Exception, *, calls: int = 1) -> Self:
        """Raise `error` from the next `calls` calls with this role; scripts stay untouched."""
        self._failures.setdefault(role, deque()).extend([error] * calls)
        return self

    def break_stream(self, role: ModelRole, *, after: int = 0) -> Self:
        """Stop the next stream of this role after `after` chunks, as a dropped connection does."""
        self._stream_breaks.setdefault(role, deque()).append(after)
        return self

    def count(self, role: ModelRole) -> int:
        return sum(record.role == role for record in self.calls)

    def model_for(self, role: ModelRole) -> ModelSpec:
        return self._models.get(role) or ModelSpec(self.provider, f"{self.provider}-{role}")

    def bound(self, models: Mapping[ModelRole, ModelSpec]) -> Self:
        """A copy with other models behind the given roles. It answers from the same scripts
        and records into the same lists, so a test keeps reading one fake."""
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
        self._begin()
        request = self._request(role, messages, prompt_id, schema_name="", json_mode=json_mode)
        result = self._result(request, _text(self._answer(request)))
        return self._done(request, result)

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        role: ModelRole,
        prompt_id: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamChunk]:
        self._begin()
        request = self._request(role, messages, prompt_id, schema_name="", json_mode=False)
        text = _text(self._answer(request))
        try:
            breaks = self._stream_breaks.get(role)
            limit = breaks.popleft() if breaks else None
            for number, token in enumerate(stream_tokens(text)):
                if limit is not None and number >= limit:
                    raise LlmUnavailableError("stream broke in transit")
                yield StreamChunk(delta=token)
            result = self._done(request, self._result(request, text), streamed=True)
            yield StreamChunk(usage=result.usage, finish_reason="stop", cost_usd=result.cost_usd)
        except GeneratorExit:
            self._failed(request, ABANDONED, streamed=True)
            raise
        except LlmUnavailableError as error:
            self._failed(request, str(error), streamed=True)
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
        if self.raw_structured:
            return await structured_call(
                self,
                messages,
                schema,
                role=role,
                prompt_id=prompt_id,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        self._begin()
        request = self._request(
            role, messages, prompt_id, schema_name=schema.__name__, json_mode=True
        )
        value = self._answer(request)
        try:
            decision = (
                value
                if isinstance(value, schema)
                else schema.model_validate(extract_json(value) if isinstance(value, str) else value)
            )
        except ValueError as error:
            raise FakeLlmUnscripted(
                f"the script for {request.role} does not match {schema.__name__}: {error}"
            ) from error
        self._done(request, self._result(request, decision.model_dump_json()))
        return decision

    async def close(self) -> None:
        return None

    def _answer(self, request: FakeRequest) -> Any:
        try:
            return self._run(request)
        except Exception as error:
            self._failed(request, f"{type(error).__name__}: {error}")
            raise

    def _run(self, request: FakeRequest) -> Any:
        self.requests.append(request)
        failures = self._failures.get(request.role)
        if failures:
            raise failures.popleft()
        for rule in self._rules.get(request.role, []):
            if rule.remaining == 0 or not rule.matches(request.text):
                continue
            if rule.remaining is not None:
                rule.remaining -= 1
            rule.hits += 1
            return rule.respond(request)
        raise FakeLlmUnscripted(f"no script answers {request.role} for {request.text!r}")

    @staticmethod
    def _request(
        role: ModelRole,
        messages: Sequence[ChatMessage],
        prompt_id: str | None,
        *,
        schema_name: str,
        json_mode: bool,
    ) -> FakeRequest:
        return FakeRequest(
            role=role,
            prompt_id=prompt_id,
            messages=tuple(messages),
            text=user_text(messages),
            schema_name=schema_name,
            json_mode=json_mode,
        )

    def _result(self, request: FakeRequest, text: str) -> LlmResult:
        prompt = sum(estimate_tokens(message["content"]) for message in request.messages)
        return LlmResult(
            text=text,
            model=self.model_for(request.role).model,
            provider=self.provider,
            usage=Usage(prompt_tokens=prompt, completion_tokens=estimate_tokens(text)),
            latency_ms=self.latency_ms,
            cost_usd=0.0,
            finish_reason="stop",
        )

    def _done(
        self, request: FakeRequest, result: LlmResult, *, streamed: bool = False
    ) -> LlmResult:
        record = LlmCallRecord(
            role=request.role,
            model=result.model,
            provider=self.provider,
            prompt_id=request.prompt_id,
            usage=result.usage,
            cost_usd=result.cost_usd,
            latency_ms=self.latency_ms,
            streamed=streamed,
        )
        self.calls.append(record)
        # The trace of the turn gets what the model saw and said; the list of calls does not.
        report(replace(record, input_text=transcript(request.messages), output_text=result.text))
        return result

    def _failed(self, request: FakeRequest, error: str, *, streamed: bool = False) -> None:
        record = LlmCallRecord(
            role=request.role,
            model=self.model_for(request.role).model,
            provider=self.provider,
            prompt_id=request.prompt_id,
            usage=Usage(),
            cost_usd=0.0,
            latency_ms=self.latency_ms,
            streamed=streamed,
            error=error,
        )
        self.calls.append(record)
        report(record)

    @staticmethod
    def _begin() -> None:
        ledger = current_ledger()
        if ledger is not None:
            ledger.begin()


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _matcher(when: str | Sequence[str] | Matcher | None) -> Matcher:
    if when is None:
        return lambda text: True
    if callable(when):
        return when
    keywords = [when] if isinstance(when, str) else list(when)
    folded = [keyword.casefold() for keyword in keywords]
    return lambda text: any(keyword in text.casefold() for keyword in folded)


def _constant(answer: Answer) -> Responder:
    return lambda request: answer
