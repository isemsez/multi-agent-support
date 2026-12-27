"""Офлайн-судья: его спрашивают по ответам из базы знаний, сверяя с тем, что получила модель."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from app.llm.fake import FakeLlm, FakeRequest
from app.llm.types import LlmUnavailableError
from app.rag.embeddings import FakeEmbedder
from app.rag.ingest import ingest_directory
from app.state.db import Database
from evals.judge import AWAY, judge_answers, judge_versions, reference
from evals.metrics import share, summarise
from evals.record import CaseResult, Turn
from tests.evals.helpers import done

pytestmark = pytest.mark.integration

KNOWLEDGE = Path(__file__).resolve().parents[3] / "data" / "knowledge"


@pytest.fixture
async def knowledge(db: Database) -> Database:
    """Тестовая база с проиндексированной базой знаний."""
    async with db.session() as session:
        await ingest_directory(session, KNOWLEDGE, FakeEmbedder())
    return db


def answer(case_id: str = "faq-a", documents: Sequence[str] = ()) -> CaseResult:
    """Ответ из базы знаний, как его записывает
    прогон, — с документами, которые называет его кейс."""
    made = done(case_id, "faq", "answered", ["answered"], said="Доставка занимает 60 дней.")
    made.expect = {"outcome": ["answered"], "cite_docs": list(documents), "cite_any": []}
    return made


def grounding(request: FakeRequest) -> dict[str, object]:
    if request.prompt_id == "eval.groundedness@1":
        return {"verdict": "unsupported", "unsupported": ["60 дней"]}
    return {"score": 2, "comment": "выдумал срок"}


def said_of(llm: FakeLlm, prompt_id: str) -> str:
    """Системная часть того, что судья получил по одному промпту."""
    request = next(request for request in llm.requests if request.prompt_id == prompt_id)
    return str(request.messages[0]["content"])


async def handed(db: Database, *documents: str):
    """Контекст: чанки, которые поиск передал модели, целиком."""
    if not documents:

        async def nothing(result: CaseResult, turn: Turn) -> None:
            return None

        return nothing

    async def found(result: CaseResult, turn: Turn) -> list[dict[str, str]]:
        return await reference(db, documents)

    return found


async def test_the_documents_of_a_case_are_read_whole_as_the_search_would_show_them(
    knowledge: Database,
) -> None:
    chunks = await reference(knowledge, ["delivery_policy"])
    # Весь активный документ, раздел за разделом, — в тех чанках, какие показал бы поиск.
    assert {chunk["source"] for chunk in chunks} == {"delivery_policy"}
    assert "Способы доставки" in {chunk["heading"] for chunk in chunks}
    assert await reference(knowledge, ["no_such_document"]) == []
    assert await reference(knowledge, []) == []


async def test_every_knowledge_answer_is_asked_twice_and_asked_apart(knowledge: Database) -> None:
    llm = FakeLlm().on("judge", grounding)

    judgements, cost = await judge_answers([answer(documents=["delivery_policy"])], llm, knowledge)

    assert [(j.groundedness, j.unsupported, j.helpfulness, j.comment) for j in judgements] == [
        ("unsupported", ["60 дней"], 2, "выдумал срок")
    ]
    assert cost == 0.0
    asked = {request.prompt_id for request in llm.requests}
    assert asked == {"eval.groundedness@1", "eval.helpfulness@1"}
    # Вопрос о полезности задают без документов, чтобы выдумка сама по себе не снижала оценку.
    assert "delivery_policy" not in said_of(llm, "eval.helpfulness@1")


async def test_an_answer_is_read_against_what_the_search_handed_the_model(
    knowledge: Database,
) -> None:
    """Предложение обоснованно, когда оно следует из чанка, который показан модели, — из
    какого раздела базы оно ни взято. Если сверять его только с документами, которые называет
    кейс, оно считается выдумкой, поэтому судья получает и чанки из остальных разделов базы."""
    llm = FakeLlm().on("judge", grounding)

    await judge_answers(
        [answer(documents=["refund_policy"])],
        llm,
        knowledge,
        context=await handed(knowledge, "faq"),
    )

    grounded = said_of(llm, "eval.groundedness@1")
    assert "Промокоды и бонусы — faq" in grounded
    assert "refund_policy" not in grounded


async def test_where_no_base_was_asked_the_answer_is_read_against_the_documents_of_the_case(
    knowledge: Database,
) -> None:
    """Закрытая книга не получает ничего: её выдумка — всё,
    чего в базе нет. Документы кейса — это то, что говорит база."""
    llm = FakeLlm().on("judge", grounding)

    await judge_answers(
        [answer(documents=["delivery_policy"])], llm, knowledge, context=await handed(knowledge)
    )

    assert "[1] Способы доставки — delivery_policy" in said_of(llm, "eval.groundedness@1")


async def test_only_answers_from_the_knowledge_base_are_judged(knowledge: Database) -> None:
    status = done("order_status-a", "order_status", "answered", ["answered"])
    pending = done("faq-b", "faq", "clarified", ["clarified"])
    silent = done("faq-c", "faq", "answered", ["answered"], said="")
    llm = FakeLlm()

    assert await judge_answers([status, pending, silent], llm, knowledge) == ([], 0.0)
    assert llm.count("judge") == 0


async def test_a_judge_that_does_not_answer_leaves_the_verdict_empty(knowledge: Database) -> None:
    made = answer(documents=["delivery_policy"])
    llm = FakeLlm().fail("judge", LlmUnavailableError("down"), calls=2)

    judgements, _ = await judge_answers([made], llm, knowledge)

    [judgement] = judgements
    assert (judgement.groundedness, judgement.helpfulness) == ("", None)
    assert judgement.unjudged == f"groundedness: {AWAY}; helpfulness: {AWAY}"
    figures = summarise([made], judgements)["judged"]
    # Прочитан один ответ, судьёй не проверен ни один — ни один не показан обоснованным.
    assert (figures["answers"], figures["unjudged"], figures["supported"]) == (
        1,
        1,
        share(0, 0),
    )


async def test_an_answer_with_no_documents_behind_it_is_asked_only_how_useful_it_is(
    knowledge: Database,
) -> None:
    made = answer()
    llm = FakeLlm().on("judge", grounding)

    judgements, _ = await judge_answers([made], llm, knowledge)

    assert (judgements[0].groundedness, judgements[0].helpfulness) == ("", 2)
    assert judgements[0].unjudged == ""
    assert [request.prompt_id for request in llm.requests] == ["eval.helpfulness@1"]
    assert summarise([made], judgements)["judged"]["without_documents"] == 1


def test_the_versions_of_the_judge_prompts_are_named_for_the_report() -> None:
    assert judge_versions() == {"eval.groundedness": 1, "eval.helpfulness": 1}
