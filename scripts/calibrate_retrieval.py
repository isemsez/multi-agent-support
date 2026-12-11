"""Finds the relevance threshold at which the knowledge base may be trusted, on labelled questions.

    uv run python scripts/calibrate_retrieval.py                  both modes of search
    uv run python scripts/calibrate_retrieval.py --mode hybrid   one mode
    uv run python scripts/calibrate_retrieval.py --from 0.4 --to 0.7 --step 0.01

A question that the knowledge base can answer must score at or above the threshold, and the
search must have found one of the documents that answer it. A question the base has nothing
about must score below it. The questions of the first kind come from the faq cases of the
golden set, with the documents each case names; of the second, from
`evals/retrieval_calibration.yaml`. For every threshold the sweep counts what would be answered
rightly, answered wrongly and not answered at all, and names the threshold with the best F1.

It asks no chat model, so it runs without a key. It needs Ollama for the embeddings, and the
database of the evals, which it makes ready as a run does.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import yaml

from app.config import Settings
from app.context import embedder_for
from app.observability.logging import configure_logging
from app.rag.embeddings import Embedder
from app.rag.retrieve import RetrievalConfig, RetrievalMode, Retriever
from app.rollout.variants import Variants
from app.runtime import run_async
from app.state.db import Database
from app.state.redis import create_redis
from evals.cases import Case, load_golden_set
from evals.report import pct
from evals.runner import eval_url, prepare_database
from evals.services import ServicesError

CALIBRATION = Path(__file__).resolve().parents[1] / "evals" / "retrieval_calibration.yaml"
OUT = Path(__file__).resolve().parents[1] / "evals" / "out" / "retrieval-calibration.md"
#: The family whose cases are questions to the knowledge base.
FAMILY = "faq"
SAID = {"hit": "нужный документ", "wrong": "не тот документ", "off": "вне базы"}

Kind = Literal["hit", "wrong", "off"]

#: What a wrong answer costs against a question handed over that the base could have answered.
#: A wrong answer misleads the customer, who comes back with it; a hand-over costs an operator
#: a minute. F1 would not tell them apart the way the design does — it prefers four answers with
#: one wrong to three with one handed over — so the threshold is chosen by this price instead.
WRONG_ANSWER = 3.0


@dataclass(frozen=True, slots=True)
class Mark:
    """One question as the search saw it: how relevant it looked, and what it really was."""

    question: str
    score: float
    kind: Kind

    @property
    def positive(self) -> bool:
        return self.kind != "off"


@dataclass(frozen=True, slots=True)
class Row:
    threshold: float
    #: Questions at or above the threshold: answered from the knowledge base.
    accepted: int
    #: Of those, answered from a document that really answers the question.
    right: int
    #: Of those, answered from the wrong documents, or from nothing that answers the question.
    wrong: int
    #: Questions the base answers, which would have been handed over instead.
    missed: int

    @property
    def precision(self) -> float:
        return self.right / self.accepted if self.accepted else 0.0

    @property
    def recall(self) -> float:
        asked = self.right + self.missed
        return self.right / asked if asked else 0.0

    @property
    def f1(self) -> float:
        precision, recall = self.precision, self.recall
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    @property
    def price(self) -> float:
        """What the threshold comes to: wrong answers at `WRONG_ANSWER`, hand-overs at one."""
        return self.wrong * WRONG_ANSWER + self.missed


def sweep(marks: Sequence[Mark], thresholds: Sequence[float]) -> list[Row]:
    """What every threshold would have made of the questions."""
    positives = sum(mark.positive for mark in marks)
    rows = []
    for value in thresholds:
        # Scores are kept to four decimals; a threshold is compared at the same precision, so
        # that "0.57" does not turn into 0.5700000000000001 on the way.
        threshold = round(value, 4)
        accepted = [mark for mark in marks if mark.score >= threshold]
        right = sum(mark.kind == "hit" for mark in accepted)
        rows.append(
            Row(
                threshold=threshold,
                accepted=len(accepted),
                right=right,
                wrong=len(accepted) - right,
                missed=positives - right,
            )
        )
    return rows


def choose(rows: Sequence[Row]) -> Row | None:
    """The threshold in the middle of the widest stretch where the price is at its lowest: as
    far from answering what should be handed over as from handing over what should be answered."""
    run = best_stretch(rows)
    return (
        min(run, key=lambda row: abs(row.threshold - (run[0].threshold + run[-1].threshold) / 2))
        if run
        else None
    )


def best_stretch(rows: Sequence[Row]) -> list[Row]:
    """The widest unbroken run of thresholds with the lowest price, from the lowest up."""
    if not rows:
        return []
    best = min(row.price for row in rows)
    runs: list[list[Row]] = []
    run: list[Row] = []
    for row in sorted(rows, key=lambda row: row.threshold):
        if row.price == best:
            run.append(row)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    return max(runs, key=lambda kept: kept[-1].threshold - kept[0].threshold)


def thresholds(first: float, to: float, step: float) -> list[float]:
    steps = round((to - first) / step)
    return [min(first + index * step, to) for index in range(steps + 1)]


def questions(cases: Sequence[Case], off_topic: Sequence[str]) -> list[tuple[str, tuple[str, ...]]]:
    """A question and the documents that answer it; none, where the base has nothing to say."""
    labelled = [
        (case.turns[0], tuple(case.expect.cite_docs or case.expect.cite_any))
        for case in cases
        if case.family == FAMILY and (case.expect.cite_docs or case.expect.cite_any)
    ]
    return [*labelled, *((question, ()) for question in off_topic)]


async def measure(
    db: Database,
    embedder: Embedder,
    labelled: Sequence[tuple[str, tuple[str, ...]]],
    mode: RetrievalMode,
) -> list[Mark]:
    """Every question as one mode of search sees it."""
    retriever = Retriever(embedder, RetrievalConfig(mode=mode))
    marks = []
    for question, documents in labelled:
        async with db.session() as session:
            found = await retriever.search(session, question)
        kind: Kind = "off"
        if documents:
            found_ids = {chunk.doc_id for chunk in found.chunks}
            kind = "hit" if set(documents) & found_ids else "wrong"
        marks.append(Mark(question, found.relevance, kind))
    return marks


def render(mode: RetrievalMode, marks: Sequence[Mark], rows: Sequence[Row], model: str) -> str:
    """The calibration of one mode, in Russian: the questions, the sweep, the choice."""
    best = choose(rows)
    positive = sum(mark.positive for mark in marks)
    head = [
        f"# Калибровка порога релевантности — `{mode}`",
        "",
        f"Дата: {datetime.now(UTC):%Y-%m-%d}; эмбеддинги: `{model}`.",
        f"Вопросов, на которые в базе есть ответ: {positive};"
        f" вне тематики: {len(marks) - positive}.",
        "",
        *_questions(marks),
        *_thresholds(rows, best),
    ]
    return "\n".join([*head, ""])


def _questions(marks: Sequence[Mark]) -> list[str]:
    """The questions by how relevant they looked: where the two kinds stop being told apart."""
    lines = [
        "## Вопросы",
        "",
        "| Вопрос | Оценка | Что найдено |",
        "|---|---|---|",
    ]
    lines += [
        f"| {mark.question} | {mark.score:.3f} | {SAID[mark.kind]} |"
        for mark in sorted(marks, key=lambda mark: -mark.score)
    ]
    return lines


def _thresholds(rows: Sequence[Row], best: Row | None) -> list[str]:
    lines = [
        "",
        "## Порог",
        "",
        "| Порог | Принято | Верно | Неверно | Пропущено | Точность | Полнота | F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        chosen = " **←**" if best is not None and row == best else ""
        lines.append(
            f"| {row.threshold:.2f}{chosen} | {row.accepted} | {row.right} | {row.wrong} |"
            f" {row.missed} | {pct(row.precision)} | {pct(row.recall)} | {row.f1:.2f} |"
        )
    if best is None:
        return [*lines, "", "Порогов в этом диапазоне нет."]
    stretch = best_stretch(rows)
    came = (
        "ни одного неверного ответа и ни одного пропущенного вопроса"
        if best.price == 0
        else f"неверных ответов — {best.wrong}, пропущенных вопросов — {best.missed}"
    )
    return [
        *lines,
        "",
        f"Лучший порог — **{best.threshold:.2f}**: середина отрезка"
        f" {stretch[0].threshold:.2f}–{stretch[-1].threshold:.2f}, где {came}"
        f" (точность {pct(best.precision)}, полнота {pct(best.recall)})."
        f" Сейчас в `config/variants.yaml`: {_in_use()}.",
        "Неверный ответ стоит здесь трёх передач оператору; чтобы принять значение, впишите его"
        " в `min_relevance` варианта — нового, не `stable`.",
    ]


def _in_use() -> str:
    variants = Variants.load()
    return ", ".join(
        f"{name} — {variants.release(name).min_relevance}" for name in ("stable", "candidate")
    )


async def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="calibrate_retrieval", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument(
        "--mode", choices=("hybrid", "vector"), action="append", help="one mode; by default both"
    )
    parser.add_argument("--from", dest="first", type=float, default=0.30)
    parser.add_argument("--to", type=float, default=0.90)
    parser.add_argument("--step", type=float, default=0.01)
    args = parser.parse_args(argv)
    if args.step <= 0 or args.first > args.to:
        parser.error("--step must be above zero, and --from must not exceed --to")
    configure_logging("ERROR")

    settings = Settings()
    redis = create_redis(settings.redis_url)
    embedder = embedder_for(settings, redis)
    off_topic = (yaml.safe_load(CALIBRATION.read_text(encoding="utf-8")) or {}).get("off_topic", [])
    labelled = questions(load_golden_set(), off_topic)
    url = eval_url(settings)
    try:
        await prepare_database(url, embedder)
        db = Database.connect(url, pool_size=2)
        try:
            parts = []
            # The parser lets only the two names of the modes through.
            modes: list[RetrievalMode] = args.mode or ["hybrid", "vector"]
            for mode in modes:
                marks = await measure(db, embedder, labelled, mode)
                rows = sweep(marks, thresholds(args.first, args.to, args.step))
                parts.append(render(mode, marks, rows, settings.embedding_model))
        finally:
            await db.dispose()
    except ServicesError as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    finally:
        await redis.aclose()
    for part in parts:
        print(part)
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_async(main()))
