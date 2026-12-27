"""Клиент, привязанный к другим моделям за ролями: что вариант делает с агентами."""

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import BaseModel, Field

from app.llm.fake import FakeLlm, FakeLlmUnscripted
from app.llm.types import ModelSpec
from tests.unit.llm.conftest import FLASH, MESSAGES, MODELS, FakeEndpoint, MakeLlm, completion

LOCAL = ModelSpec("ollama", "qwen3:4b")


class Decision(BaseModel):
    intent: Literal["faq"]
    confidence: float = Field(ge=0, le=1)


async def test_the_bound_client_sends_the_model_of_the_variant_for_its_role(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(completion("Вернуть можно в течение 14 дней."))
    client = make_llm()

    result = await client.bound({"router": LOCAL}).complete(MESSAGES, role="router")

    assert endpoint.requests[0]["model"] == "qwen3:4b"
    # Модель, которую проект обслуживает сам, ничего не стоит, что бы она ни ответила.
    assert (result.provider, result.cost_usd) == ("ollama", 0.0)
    # Роли, которых вариант не называет, сохраняют свои модели, и клиент остаётся прежним.
    assert client.bound({"router": LOCAL}).model_for("answer") == MODELS["answer"]
    assert client.model_for("router") == FLASH


async def test_what_is_bound_shares_the_connections_of_the_client(
    make_llm: MakeLlm, endpoint: FakeEndpoint
) -> None:
    endpoint.then(completion("ok"))
    client = make_llm()

    await client.bound({"router": LOCAL}).complete(MESSAGES, role="answer")

    # Соединение, открытое привязанным клиентом,
    # принадлежит самому клиенту: закрывать дважды нечего.
    assert list(client._clients) == ["deepseek"]


async def test_the_bound_fake_answers_from_the_same_scripts_and_records_into_the_same_lists() -> (
    None
):
    fake = FakeLlm().decides("router", {"intent": "faq", "confidence": 0.9}, times=1)
    bound = fake.bound({"router": LOCAL})

    assert bound is not fake
    assert bound.model_for("router") == LOCAL
    assert bound.model_for("answer") == fake.model_for("answer")

    decision = await bound.structured(MESSAGES, Decision, role="router")

    assert decision.intent == "faq"
    # Подставная модель одна: вызов лежит там, куда смотрит тест, — под моделью варианта.
    assert [(call.role, call.model) for call in fake.calls] == [("router", "qwen3:4b")]
    # А сценарий, который он исчерпал, исчерпан для обоих.
    with pytest.raises(FakeLlmUnscripted):
        await fake.structured(MESSAGES, Decision, role="router")
