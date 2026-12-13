"""The offline judge: what a model says of the answers of a run, against what the model was given.

The check inside a turn asks whether an answer follows from the chunks that were found for it.
This one asks the same of every arm, and asks it of the whole answer: does every claim of it
follow from what the search handed the model for that question, and does it help the customer.
Whether the answer rested on the documents the case names is asked without a model, by the
check of citations. The closed book is handed nothing: it is read against the documents the case
names, and what it says that they do not carry is its invention.

The two questions are asked apart from each other, so that finding an invention does not by
itself lower the score for usefulness. The versions of both prompts are written into the report.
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
#: The family whose answers are judged: the answers written from the knowledge base.
JUDGED_FAMILY = "faq"
#: The role the judge speaks through: the large model, as the settings name it.
JUDGE: ModelRole = "judge"
AWAY = "judge unavailable"
#: How many answers the judge reads at once.
AT_ONCE = 4

#: What the search handed the model for one question, as a prompt shows chunks; `None` where
#: the arm asked no base at all.
Context = Callable[[CaseResult, Turn], Awaitable[Sequence[dict[str, str]] | None]]


class Grounded(BaseModel):
    verdict: Literal["supported", "partial", "unsupported"]
    #: The claims of the answer that the documents do not carry.
    unsupported: list[str] = Field(default_factory=list)


class Helpful(BaseModel):
    score: int = Field(ge=1, le=5)
    comment: str = ""


def judge_versions() -> dict[str, int]:
    """The version of every prompt the judge reads, as things stand."""
    return PromptRegistry(PROMPTS).active_versions()


def documents_of(result: CaseResult) -> list[str]:
    """The documents the case says an answer rests on: those it must cite, and those it may."""
    expect = result.expect
    return sorted({*expect.get("cite_docs", []), *(expect.get("cite_any") or [])})


def answered(turn: Turn) -> bool:
    """A turn that gave an answer: closed as one, with something said."""
    return turn.outcome == "answered" and bool(shown(turn))


def shown(turn: Turn) -> str:
    return "\n".join(text for text in turn.said if text.strip())


async def reference(db: Database, doc_ids: Sequence[str]) -> list[dict[str, str]]:
    """The active text of the documents, as the search would have shown their chunks."""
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
    """A chunk as a prompt shows it: with a heading and a named source."""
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
    """Judge every knowledge answer of the run: the judgements, and what asking the judge cost.

    `context` tells, for an answer, what the search handed the model for its question. Without
    it — or where it answers `None` — the answer is read against the documents the case names.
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
            # What the model was shown: a claim that follows from it is grounded, whichever
            # section of the base it comes from — the check of citations says which documents
            # the answer had to rest on.
            chunks: list[dict[str, str]] = list(given)
        else:
            # The closed book: handed nothing, and read against the documents the case names.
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
