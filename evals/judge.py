"""Офлайн-судья: что говорит модель об ответах прогона, сверив их с тем, что ей было дано.

Проверка внутри хода спрашивает, следует ли ответ из чанков, найденных для него. Судья
спрашивает то же на каждой руке, но обо всём ответе. Следует ли каждое его утверждение
из того, что поиск дал модели на этот вопрос? И помогает ли ответ клиенту? Без модели
проверяют, опирается ли ответ на документы, названные в кейсе, — проверкой цитат. Закрытой
книге не дают ничего: её сверяют с документами кейса, и то, чего в них нет, — её выдумка.

Два вопроса задают по отдельности, чтобы найденная выдумка сама по себе
не снижала оценку полезности. Версии обоих промптов записываются в отчёт.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select

from app.llm.ledger import call_budget
from app.llm.types import LlmClient, LlmError, ModelRole
from app.prompts import PromptRegistry
from app.state.db import Database
from app.state.models import RagChunk, RagIndexVersion
from evals.record import CaseResult, Judgement, Turn

PROMPTS = Path(__file__).parent / "prompts"
#: Семейство, чьи ответы судят: ответы, написанные по базе знаний.
JUDGED_FAMILY = "faq"
#: Роль, через которую говорит судья: большая модель, как она называется в настройках.
JUDGE: ModelRole = "judge"
AWAY = "judge unavailable"
#: Сколько ответов судья читает за раз.
AT_ONCE = 4

#: Что поиск дал модели на один вопрос — в том виде, как промпт
#: показывает чанки; `None`, если рука вовсе не спрашивала базу.
Context = Callable[[CaseResult, Turn], Awaitable[Sequence[dict[str, str]] | None]]


class Grounded(BaseModel):
    verdict: Literal["supported", "partial", "unsupported"]
    #: Утверждения ответа, которых нет в документах.
    unsupported: list[str] = Field(default_factory=list)


class Helpful(BaseModel):
    score: int = Field(ge=1, le=5)
    comment: str = ""


def judge_versions() -> dict[str, int]:
    """Версия каждого промпта, который читает судья, в текущем виде."""
    return PromptRegistry(PROMPTS).active_versions()


def documents_of(result: CaseResult) -> list[str]:
    """Документы, на которые, по кейсу, опирается ответ:
    те, что он обязан цитировать, и те, что может."""
    expect = result.expect
    return sorted({*expect.get("cite_docs", []), *(expect.get("cite_any") or [])})


def answered(turn: Turn) -> bool:
    """Ход, который дал ответ: закрыт как ответ, и клиенту что-то сказано."""
    return turn.outcome == "answered" and bool(shown(turn))


def shown(turn: Turn) -> str:
    return "\n".join(text for text in turn.said if text.strip())


async def reference(db: Database, doc_ids: Sequence[str]) -> list[dict[str, str]]:
    """Актуальный текст документов — в том виде, как поиск показал бы их чанки."""
    if not doc_ids:
        return []
    query = (
        select(RagChunk)
        .join(
            RagIndexVersion,
            (RagChunk.doc_id == RagIndexVersion.doc_id)
            & (RagChunk.version == RagIndexVersion.version),
        )
        .where(RagChunk.doc_id.in_(list(doc_ids)), RagIndexVersion.is_active)
        .order_by(RagChunk.doc_id, RagChunk.position)
    )
    async with db.session() as session:
        chunks = (await session.scalars(query)).all()
    return [piece(chunk.doc_id, chunk.heading_path, chunk.content) for chunk in chunks]


def piece(doc_id: str, heading_path: Sequence[str], content: str) -> dict[str, str]:
    """Чанк в том виде, как его показывает промпт: с заголовком и названием источника."""
    return {
        "heading": " / ".join(heading_path[-1:]) or doc_id,
        "source": doc_id,
        "content": content,
    }


async def judge_answers(
    results: Sequence[CaseResult],
    llm: LlmClient,
    db: Database,
    *,
    context: Context | None = None,
) -> tuple[list[Judgement], float]:
    """Судить каждый ответ из базы знаний в прогоне: вердикты и то, во что обошёлся запрос к судье.

    `context` по каждому ответу сообщает, что поиск дал модели на его вопрос. Без него
    — или когда он отвечает `None` — ответ сверяют с документами, названными в кейсе.
    """
    prompts = PromptRegistry(PROMPTS)
    wanted = [
        (result, index, turn)
        for result in results
        if result.family == JUDGED_FAMILY
        for index, turn in enumerate(result.turns)
        if answered(turn)
    ]
    gate = asyncio.Semaphore(AT_ONCE)
    with call_budget(2 * len(wanted)) as ledger:
        judged = await asyncio.gather(
            *(
                _one(result, index, turn, llm, db, prompts, gate, context)
                for result, index, turn in wanted
            )
        )
    return list(judged), round(ledger.cost_usd, 6)


async def _one(
    result: CaseResult,
    index: int,
    turn: Turn,
    llm: LlmClient,
    db: Database,
    prompts: PromptRegistry,
    gate: asyncio.Semaphore,
    context: Context | None = None,
) -> Judgement:
    answer = shown(turn)
    judgement = Judgement(case_id=result.id, turn=index, question=turn.text, answer=answer)
    async with gate:
        given = await context(result, turn) if context is not None else None
        if given is not None:
            # То, что показали модели: утверждение, следующее из этого,
            # обоснованно — из какого бы раздела базы оно ни было. О том, на
            # какие документы обязан был опереться ответ, говорит проверка цитат.
            chunks: list[dict[str, str]] = list(given)
        else:
            # Закрытая книга: ей не дают ничего и сверяют её с документами, названными в кейсе.
            documents = documents_of(result)
            chunks = await reference(db, documents) if documents else []
        if chunks:
            prompt = prompts.render(
                "eval.groundedness", text=turn.text, answer=answer, chunks=chunks
            )
            try:
                grounded = await llm.structured(
                    prompt.messages,
                    Grounded,
                    role=JUDGE,
                    prompt_id=f"eval.groundedness@{prompt.version}",
                    temperature=0.0,
                )
            except LlmError:
                judgement.unjudged = "groundedness: " + AWAY
            else:
                judgement.groundedness = grounded.verdict
                judgement.unsupported = grounded.unsupported
        prompt = prompts.render("eval.helpfulness", text=turn.text, answer=answer)
        try:
            helpful = await llm.structured(
                prompt.messages,
                Helpful,
                role=JUDGE,
                prompt_id=f"eval.helpfulness@{prompt.version}",
                temperature=0.0,
            )
        except LlmError:
            judgement.unjudged = "; ".join(
                part for part in (judgement.unjudged, "helpfulness: " + AWAY) if part
            )
        else:
            judgement.helpfulness = helpful.score
            judgement.comment = helpful.comment.strip()
    return judgement
