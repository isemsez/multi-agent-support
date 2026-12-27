"""Скриптованная подставная модель: сценарии по ключевым
словам, лимиты использования, сбои, потоки, сырой режим."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from app.llm.fake import FakeLlm, FakeLlmUnscripted
from app.llm.ledger import call_budget
from app.llm.types import (
    ABANDONED,
    ChatMessage,
    LlmError,
    LlmUnavailableError,
    ModelRole,
    StreamChunk,
    estimate_tokens,
    stream_tokens,
)


class Decision(BaseModel):
    intent: str


def message(text: str) -> list[ChatMessage]:
    return [{"role": "user", "content": text}]


async def collect(fake: FakeLlm, text: str, role: ModelRole = "answer") -> list[StreamChunk]:
    return [chunk async for chunk in fake.stream(message(text), role=role)]


async def test_scripts_match_by_keywords_case_insensitively() -> None:
    fake = (
        FakeLlm()
        .decides("router", {"intent": "refund"}, when=["возврат", "вернуть"])
        .decides("router", {"intent": "order_status"})
    )

    refund = await fake.structured(message("Хочу ВЕРНУТЬ товар"), Decision, role="router")
    status = await fake.structured(message("Где заказ?"), Decision, role="router")

    assert (refund.intent, status.intent) == ("refund", "order_status")


async def test_scripts_are_per_role() -> None:
    fake = FakeLlm().decides("router", {"intent": "refund"})

    with pytest.raises(FakeLlmUnscripted, match="judge"):
        await fake.structured(message("возврат"), Decision, role="judge")


async def test_a_rule_limited_in_uses_runs_out() -> None:
    fake = FakeLlm().says("router", "once", times=1).says("router", "then")

    first = await fake.complete(message("а"), role="router")
    second = await fake.complete(message("б"), role="router")
    third = await fake.complete(message("в"), role="router")

    assert [first.text, second.text, third.text] == ["once", "then", "then"]


async def test_an_unscripted_call_fails_the_test_loudly() -> None:
    fake = FakeLlm().says("router", "only about refunds", when="возврат")

    with pytest.raises(AssertionError, match="Нет") as error:
        await fake.complete(message("Нет ничего про это"), role="router")

    assert not isinstance(error.value, LlmError)
    assert fake.calls[-1].error is not None


async def test_a_responder_sees_the_request() -> None:
    fake = FakeLlm().on("slot", lambda request: {"order_id": request.text.upper().strip()})
    messages = [{"role": "system", "content": "Извлеки номер"}, *message(" ord-1001 ")]

    class Slots(BaseModel):
        order_id: str

    slots = await fake.structured(messages, Slots, role="slot", prompt_id="action.slots")

    assert slots.order_id == "ORD-1001"
    request = fake.requests[0]
    assert request.text == " ord-1001 "
    assert request.messages == tuple(messages)
    assert (request.schema_name, request.prompt_id, request.json_mode) == (
        "Slots",
        "action.slots",
        True,
    )


async def test_a_script_that_does_not_fit_the_schema_is_a_test_bug() -> None:
    class Strict(BaseModel):
        intent: str

    fake = FakeLlm().decides("router", {"intent": "refund", "extra": 1}, times=1)

    # Лишние поля pydantic игнорирует; отсутствующее поле — нет.
    assert (await fake.structured(message("x"), Strict, role="router")).intent == "refund"
    fake.decides("router", {"other": 1})
    with pytest.raises(FakeLlmUnscripted, match="Strict"):
        await fake.structured(message("x"), Strict, role="router")


async def test_failures_are_raised_before_scripts_and_leave_them_untouched() -> None:
    fake = (
        FakeLlm()
        .fail("router", LlmUnavailableError("timeout"))
        .decides("router", {"intent": "faq"})
    )

    with pytest.raises(LlmUnavailableError, match="timeout"):
        await fake.structured(message("вопрос"), Decision, role="router")
    decision = await fake.structured(message("вопрос"), Decision, role="router")

    assert decision.intent == "faq"
    assert [record.error for record in fake.calls] == ["LlmUnavailableError: timeout", None]


async def test_failures_can_last_several_calls() -> None:
    fake = FakeLlm().fail("router", LlmUnavailableError("down"), calls=2).says("router", "up")

    for _ in range(2):
        with pytest.raises(LlmUnavailableError):
            await fake.complete(message("x"), role="router")
    assert (await fake.complete(message("x"), role="router")).text == "up"


async def test_text_answers_stream_as_word_chunks_ended_by_usage() -> None:
    fake = FakeLlm().says("answer", "Заказ будет завтра.")

    events = await collect(fake, "когда приедет заказ")

    assert "".join(chunk.delta for chunk in events) == "Заказ будет завтра."
    assert all(chunk.delta for chunk in events[:-1])
    final = events[-1]
    assert final.usage is not None
    assert final.usage.completion_tokens == estimate_tokens("Заказ будет завтра.")
    assert final.finish_reason == "stop"


async def test_a_stream_can_break_in_the_middle() -> None:
    fake = FakeLlm().says("answer", "Первое второе третье").break_stream("answer", after=2)

    with pytest.raises(LlmUnavailableError, match="broke"):
        await collect(fake, "привет")

    assert fake.count("answer") == 1
    assert fake.calls[0].error is not None
    # Разрыв исчерпан: следующий поток целый.
    assert "".join(chunk.delta for chunk in await collect(fake, "привет")) == "Первое второе третье"


async def test_a_stream_abandoned_by_the_consumer_is_recorded() -> None:
    fake = FakeLlm().says("answer", "первое второе третье")

    with call_budget(5) as ledger:
        stream = fake.stream(message("привет"), role="answer")
        async for _ in stream:
            break
        await stream.aclose()

    assert len(ledger.records) == 1
    assert ledger.records[0].error == ABANDONED


async def test_raw_mode_runs_the_real_repair_loop() -> None:
    fake = FakeLlm()
    fake.raw_structured = True
    fake.says("router", "мусор", times=1).says("router", '{"intent": "faq"}')

    decision = await fake.structured(message("вопрос"), Decision, role="router")

    assert decision.intent == "faq"
    assert fake.count("router") == 2
    assert fake.requests[0].json_mode is True


async def test_calls_are_counted_per_role_and_in_the_ledger() -> None:
    fake = FakeLlm().says("router", "а").says("answer", "б")

    with call_budget(5) as ledger:
        await fake.complete(message("x"), role="router")
        await fake.complete(message("x"), role="answer", prompt_id="answer.compose")

    assert (fake.count("router"), fake.count("answer"), fake.count("judge")) == (1, 1, 0)
    assert [record.model for record in ledger.records] == ["fake-router", "fake-answer"]
    assert ledger.records[1].prompt_id == "answer.compose"


async def test_a_model_instance_script_is_returned_as_is() -> None:
    decision = Decision(intent="cancel")
    fake = FakeLlm().on("router", decision)

    assert await fake.structured(message("отменить"), Decision, role="router") is decision


def test_stream_tokens_keep_whitespace_with_the_word_before_it() -> None:
    assert stream_tokens("Заказ  будет\nзавтра.") == ["Заказ  ", "будет\n", "завтра."]
