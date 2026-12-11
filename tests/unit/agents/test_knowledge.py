"""Knowledge: the answer is written from the chunks, the judge checks it against them."""

from __future__ import annotations

from app.agents.knowledge import KnowledgeAgent
from app.llm.fake import FakeLlm
from app.llm.types import LlmUnavailableError
from app.orchestrator.state import RetrievedChunk
from app.prompts import PromptRegistry

CHUNKS = [
    RetrievedChunk(
        chunk_id="c1",
        doc_id="refund_policy",
        version="2",
        position=2,
        heading_path=["Политика возврата товаров", "Сроки возврата"],
        content="Вернуть товар можно в течение 14 дней после получения.",
    ),
    RetrievedChunk(
        chunk_id="c2",
        doc_id="refund_policy",
        version="2",
        position=3,
        heading_path=["Политика возврата товаров", "Способ возврата"],
        content="Деньги возвращаются на карту, с которой была оплата.",
    ),
]


def knowledge(fake: FakeLlm) -> KnowledgeAgent:
    return KnowledgeAgent(fake, PromptRegistry())


async def test_an_answer_is_written_from_the_chunks() -> None:
    fake = FakeLlm().says("answer", "Вернуть товар можно в течение 14 дней [1].")

    text = await knowledge(fake).compose("какой срок возврата", CHUNKS)

    assert text == "Вернуть товар можно в течение 14 дней [1]."
    request = fake.requests[0]
    # Which prompt, not which version: the version is the variant's to choose.
    assert request.prompt_id is not None and request.prompt_id.startswith("knowledge.answer@")
    assert "[1] Сроки возврата — refund_policy v2" in request.messages[0]["content"]
    assert "Деньги возвращаются на карту" in request.messages[0]["content"]
    assert request.messages[-1]["content"] == "Вопрос клиента: какой срок возврата"


async def test_a_streamed_answer_is_passed_on_piece_by_piece() -> None:
    fake = FakeLlm().says("answer", "Вернуть товар можно [1]. Деньги — на карту [2].")
    seen: list[str] = []

    text = await knowledge(fake).compose("как вернуть", CHUNKS, emit=seen.append)

    assert "".join(seen) == text
    assert len(seen) > 1


async def test_the_judge_reads_the_answer_against_the_chunks() -> None:
    fake = FakeLlm().decides("groundedness", {"verdict": "supported", "unsupported": []})

    verdict = await knowledge(fake).judge("как вернуть", "В течение 14 дней [1].", CHUNKS)

    assert verdict.verdict == "supported"
    request = fake.requests[0]
    assert request.prompt_id == "knowledge.groundedness@1"
    assert "Ответ консультанта: В течение 14 дней [1]." in request.messages[-1]["content"]
    assert "14 дней после получения" in request.messages[0]["content"]


async def test_without_a_judge_the_answer_is_unproven() -> None:
    fake = FakeLlm().fail("groundedness", LlmUnavailableError("down"))

    verdict = await knowledge(fake).judge("как вернуть", "В течение 14 дней [1].", CHUNKS)

    assert verdict.verdict == "unsupported"
    assert verdict.unsupported == ["judge unavailable"]
