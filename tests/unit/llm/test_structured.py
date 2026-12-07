"""JSON extraction and the validate-and-repair loop."""

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import BaseModel, Field

from app.llm.fake import FakeLlm
from app.llm.structured import StructuredOutputError, extract_json, structured_call
from app.llm.types import ChatMessage
from tests.unit.llm.conftest import MESSAGES


class Decision(BaseModel):
    intent: Literal["refund", "order_status", "faq"]
    confidence: float = Field(ge=0, le=1)


@pytest.mark.parametrize(
    "text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Вот ответ: {"a": 1}. Конец.']
)
def test_json_is_found_bare_fenced_or_in_prose(text: str) -> None:
    assert extract_json(text) == {"a": 1}


@pytest.mark.parametrize("text", ["", "no json here", "{", '{"a": 1'])
def test_text_without_a_json_object_is_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        extract_json(text)


async def test_a_valid_answer_costs_one_call() -> None:
    fake = FakeLlm().says("router", '{"intent": "refund", "confidence": 0.9}')

    decision = await structured_call(
        fake, MESSAGES, Decision, role="router", prompt_id="router.classify"
    )

    assert decision == Decision(intent="refund", confidence=0.9)
    assert fake.count("router") == 1
    request = fake.requests[0]
    assert request.json_mode is True
    assert request.prompt_id == "router.classify"
    # JSON mode needs the word "json" and the schema in the prompt, before the conversation.
    assert "json" in request.messages[0]["content"].lower()
    assert '"intent"' in request.messages[0]["content"]
    assert request.messages[1] == MESSAGES[0]


async def test_an_invalid_answer_is_repaired_once() -> None:
    fake = (
        FakeLlm()
        .says("router", '{"intent": "complaint", "confidence": 0.9}', times=1)
        .says("router", '{"intent": "faq", "confidence": 0.4}')
    )

    decision = await structured_call(fake, MESSAGES, Decision, role="router")

    assert decision.intent == "faq"
    assert fake.count("router") == 2
    bad_answer, complaint = fake.requests[1].messages[-2:]
    assert bad_answer["role"] == "assistant"
    assert "complaint" in bad_answer["content"]
    assert complaint["role"] == "user"
    assert "схеме" in complaint["content"]


async def test_two_invalid_answers_end_in_an_error_with_the_raw_text() -> None:
    fake = FakeLlm().says("router", "not json at all")

    with pytest.raises(StructuredOutputError) as error:
        await structured_call(fake, MESSAGES, Decision, role="router")

    assert error.value.raw == "not json at all"
    assert fake.count("router") == 2


async def test_the_instruction_follows_the_system_prompt() -> None:
    fake = FakeLlm().says("router", '{"intent": "faq", "confidence": 0.5}')
    with_system: list[ChatMessage] = [
        {"role": "system", "content": "Ты маршрутизатор."},
        *MESSAGES,
    ]

    await structured_call(fake, with_system, Decision, role="router")

    contents = [message["content"] for message in fake.requests[0].messages]
    assert contents[0] == "Ты маршрутизатор."
    assert contents[1].startswith("Ответь одним валидным JSON")
