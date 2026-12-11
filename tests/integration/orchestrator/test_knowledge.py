"""Knowledge answers: written from the found chunks and checked before the customer sees them;
closed book, written from the model alone, with only the checks that need no base."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from app.llm.types import LlmUnavailableError
from app.orchestrator import texts
from app.rag.embeddings import FakeEmbedder
from tests.integration.orchestrator.conftest import (
    Harness,
    done_of,
    message_of,
    of_type,
    routes,
    steps_of,
    ticket_of,
)

pytestmark = pytest.mark.integration

QUESTION = "Как оплатить заказ?"
ANSWER = "Заказ можно оплатить картой, через СБП или частями на четыре платежа [1]."


def knows(
    harness: Harness, *, answer: str = ANSWER, verdict: str = "supported", **options: Any
) -> None:
    """The model writes `answer`; the judge calls it `verdict`."""
    routes(harness.llm, "faq")
    harness.llm.says("answer", answer, **options)
    harness.llm.decides("groundedness", {"verdict": verdict, "unsupported": []}, **options)


def citations_of(events: list) -> list[dict[str, Any]]:
    return [dict(citation) for citation in of_type(events, "message")[-1].data["citations"]]


async def test_a_question_is_answered_from_the_knowledge_base_with_a_source(
    harness: Harness,
) -> None:
    knows(harness)

    events = await harness.send(QUESTION)

    message = of_type(events, "message")[-1].data
    assert message["text"] == ANSWER
    assert message["kind"] == "answer"
    citation = citations_of(events)[0]
    assert (citation["index"], citation["doc_id"], citation["version"]) == (1, "faq", "1")
    assert citation["heading_path"][0] == "Частые вопросы"
    # Nothing is streamed in the strict mode: the answer is shown whole, once it has passed.
    assert of_type(events, "delta") == []
    assert done_of(events)["outcome"] == "answered"
    assert [record.role for record in harness.llm.calls] == ["router", "answer", "groundedness"]
    assert steps_of(events)[-3:] == ["answer", "qa", "finish"]
    stats = await harness.stats()
    # Which prompts ran; the versions are the variant's to choose.
    assert {prompt.split("@")[0] for prompt in stats[0]["prompts"]["used"]} == {
        "knowledge.answer",
        "knowledge.groundedness",
        "router.classify",
    }


async def test_in_stream_mode_the_answer_arrives_piece_by_piece(harness: Harness) -> None:
    harness.release = harness.release.model_copy(update={"qa_mode": "stream"})
    knows(harness)

    events = await harness.send(QUESTION)

    deltas = "".join(str(event.data["text"]) for event in of_type(events, "delta"))
    assert deltas == ANSWER
    assert message_of(events) == ANSWER
    types = [event.type for event in events]
    assert types.index("delta") < types.index("message")
    assert done_of(events)["ttfb_ms"] <= done_of(events)["latency_ms"]
    assert (await harness.stats())[0]["outcome"] == "answered"


async def test_a_draft_that_fails_a_check_is_rewritten_before_any_judge_sees_it(
    harness: Harness,
) -> None:
    # The first draft names no source; the second does.
    harness.llm.decides("router", {"intent": "faq", "confidence": 0.95})
    harness.llm.says("answer", "Картой или через СБП.", times=1)
    harness.llm.says("answer", ANSWER)
    harness.llm.decides("groundedness", {"verdict": "supported"})

    events = await harness.send(QUESTION)

    assert message_of(events) == ANSWER
    assert harness.llm.count("answer") == 2
    assert harness.llm.count("groundedness") == 1
    assert all("Картой или через СБП" not in str(event.data) for event in events)


async def test_an_answer_the_judge_doubts_is_rewritten_once(harness: Harness) -> None:
    knows(harness, answer="Первый вариант [1].", verdict="unsupported", times=1)
    knows(harness, answer="Второй вариант [1].", verdict="supported")

    events = await harness.send(QUESTION)

    assert message_of(events) == "Второй вариант [1]."
    assert "Первый вариант" not in [str(event.data.get("text")) for event in events]
    assert (harness.llm.count("answer"), harness.llm.count("groundedness")) == (2, 2)


async def test_an_answer_nobody_can_vouch_for_is_never_shown(harness: Harness) -> None:
    knows(harness, answer="Выдумка модели [1].", verdict="unsupported")

    events = await harness.send(QUESTION)

    ticket = ticket_of(events)
    assert ticket["reason"] == "UNGROUNDED_ANSWER"
    assert message_of(events) == texts.unsure_answer(ticket["ticket_id"])
    assert done_of(events)["outcome"] == "escalated"
    assert all("Выдумка" not in str(event.data) for event in events)
    assert harness.llm.count("answer") == 2


async def test_a_judge_that_is_away_proves_nothing(harness: Harness) -> None:
    routes(harness.llm, "faq")
    harness.llm.says("answer", ANSWER)
    harness.llm.fail("groundedness", LlmUnavailableError("judge is down"), calls=2)

    events = await harness.send(QUESTION)

    assert ticket_of(events)["reason"] == "UNGROUNDED_ANSWER"
    assert harness.llm.count("answer") == 2


async def test_a_card_number_in_a_draft_escalates_as_a_guardrail(harness: Harness) -> None:
    knows(harness, answer="Оплатите картой 4111 1111 1111 1111 [1].")

    events = await harness.send(QUESTION)

    ticket = ticket_of(events)
    assert ticket["reason"] == "GUARDRAIL"
    assert message_of(events) == texts.handed_over(ticket["ticket_id"])
    assert all("4111" not in str(event.data) for event in events)
    assert harness.llm.count("groundedness") == 0


async def test_in_stream_mode_a_doubtful_draft_is_followed_by_an_honest_message(
    harness: Harness,
) -> None:
    harness.release = harness.release.model_copy(update={"qa_mode": "stream"})
    knows(harness, verdict="unsupported")

    events = await harness.send(QUESTION)

    # The streamed words cannot be taken back; the customer is told plainly not to rely on them.
    assert "".join(str(event.data["text"]) for event in of_type(events, "delta")) == ANSWER
    assert message_of(events) == texts.unsure_answer(ticket_of(events)["ticket_id"])


async def test_a_question_the_base_cannot_answer_is_handed_to_a_person(harness: Harness) -> None:
    routes(harness.llm, "faq")

    events = await harness.send("Как приготовить борщ?")

    assert ticket_of(events)["reason"] == "NO_RELEVANT_POLICY"
    assert message_of(events) == texts.handed_over(ticket_of(events)["ticket_id"])
    assert [record.role for record in harness.llm.calls] == ["router"]
    stored = await harness.store.open_ticket(harness.conversation.id)
    assert stored is not None
    assert stored.summary["recommended"] == (
        "В базе знаний нет ответа: ответить вручную и пополнить базу."
    )


async def test_a_question_is_handed_to_a_person_when_the_model_is_away(harness: Harness) -> None:
    routes(harness.llm, "faq")
    harness.llm.fail("answer", LlmUnavailableError("no key"))

    events = await harness.send(QUESTION)

    # Nothing can be written from the knowledge base without the model: the question goes on.
    assert ticket_of(events)["reason"] == "TOOL_FAILURE"
    assert message_of(events) == texts.handed_over(ticket_of(events)["ticket_id"])
    assert harness.llm.count("answer") == 1


async def test_a_rewrite_that_cannot_be_made_is_handed_over_too(harness: Harness) -> None:
    routes(harness.llm, "faq")
    calls: list[int] = []

    def answer(request: object) -> str:
        calls.append(1)
        if len(calls) > 1:
            raise LlmUnavailableError("the model went away")
        return "Ответ без источника."

    harness.llm.on("answer", answer)

    events = await harness.send(QUESTION)

    assert ticket_of(events)["reason"] == "TOOL_FAILURE"
    assert all("Ответ без источника" not in str(event.data) for event in events)


class CountingEmbedder:
    """The embedder of the harness, behind a count of how many times it was asked."""

    def __init__(self, inner: FakeEmbedder) -> None:
        self._inner = inner
        self.calls = 0

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return await self._inner.embed(texts)


def closed_book(harness: Harness) -> CountingEmbedder:
    """The arm of an experiment that has no knowledge base: the model answers from itself."""
    harness.release = harness.release.model_copy(update={"rag_mode": "none"})
    counting = CountingEmbedder(harness.runtime.embedder)
    harness.runtime.embedder = counting
    routes(harness.llm, "faq")
    return counting


async def test_closed_book_the_model_answers_alone_and_nothing_vouches_for_it(
    harness: Harness,
) -> None:
    counting = closed_book(harness)
    harness.llm.says("answer", "Обычно товар возвращают в течение тридцати дней.")

    events = await harness.send("В течение скольких дней можно вернуть товар?")

    assert message_of(events) == "Обычно товар возвращают в течение тридцати дней."
    # No source is cited, because none was looked for: the embeddings were never asked.
    assert citations_of(events) == []
    assert counting.calls == 0
    assert done_of(events)["outcome"] == "answered"
    # No judge either: what is there to hold the answer against?
    assert [record.role for record in harness.llm.calls] == ["router", "answer"]
    assert harness.llm.requests[-1].prompt_id == "knowledge.answer_bare@1"
    stats = await harness.stats()
    assert stats[0]["prompts"]["used"] == ["knowledge.answer_bare@1", "router.classify@1"]


async def test_closed_book_keeps_the_checks_that_need_no_base(harness: Harness) -> None:
    closed_book(harness)
    harness.llm.says("answer", "Списали с карты 4111 1111 1111 1111.", times=1)
    harness.llm.says("answer", "Списание видно в приложении банка.")

    events = await harness.send("С чего списались деньги?")

    # The first draft named a card number: rewritten once, and never shown.
    assert harness.llm.count("answer") == 2
    assert message_of(events) == "Списание видно в приложении банка."
    assert harness.llm.count("groundedness") == 0
    assert done_of(events)["outcome"] == "answered"
