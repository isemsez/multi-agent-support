"""Выборка, которую проверяет человек, и то, что из неё выходит после проверки.

    uv run python -m evals.review stable-20261211-120000 --size 20   # write the sample
    uv run python -m evals.review stable-20261211-120000 --read      # read what was filled in

Судья — модель. Прежде чем верить его вердиктам, их сверяют с вердиктами человека
    на выборке: каждый ответ, в котором судья сомневался, и случайная доля
    остальных. Человек вписывает для каждого вердикт и оценку. Вторая команда
    считает, как часто судья и человек совпали, и добавляет это в отчёт о прогоне.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from typing import Any

from evals.compare import OUT, load
from evals.record import Judgement
from evals.report import VERDICT, kappa_text, pct, report

#: Куда записывается выборка.
SAMPLE = OUT / "manual_review_sample.md"
#: Какие ответы читаются обратно. Вердикт — один из этих трёх; оценка — от одного до пяти.
VERDICTS = tuple(VERDICT)
SAMPLED = 20


def sample(
    judgements: Sequence[Judgement | dict[str, Any]], *, size: int = SAMPLED, seed: int = 0
) -> list[dict[str, Any]]:
    """Каждый ответ, который судья не назвал обоснованным,
    и достаточно остальных, чтобы заполнить выборку."""
    judgements = _plain(judgements)
    doubted = [j for j in judgements if j.get("groundedness") in ("partial", "unsupported")]
    named = {(j["case_id"], j["turn"]) for j in doubted}
    rest = [j for j in judgements if (j["case_id"], j["turn"]) not in named]
    fate = random.Random(seed)
    fate.shuffle(rest)
    if len(doubted) > size:
        # Сомнений больше, чем вмещает выборка: в выборку берут и сомнения.
        fate.shuffle(doubted)
        doubted = doubted[:size]
    chosen = [*doubted, *rest[: max(size - len(doubted), 0)]]
    return sorted(chosen, key=lambda j: (j["case_id"], j["turn"]))


def write_sample(run: dict[str, Any], path: Path = SAMPLE) -> int:
    """Выборка прогона с таблицей для заполнения в конце."""
    chosen = sample(run["judgements"])
    if not chosen:
        return 0
    lines = [
        "# Ручная проверка ответов судьи",
        "",
        f"Прогон: `{run['run']['name']}` (рука `{run['arm']['name']}`). Выборка: {len(chosen)} "
        "ответов — все, в которых судья сомневался (partial, unsupported), и случайные "
        "из остальных.",
        "",
        "Заполните таблицу в конце файла: groundedness — supported, partial или unsupported; "
        "helpfulness — целое от 1 до 5; примечание — по желанию. Затем выполните "
        f"`uv run python -m evals.review {run['run']['name']} --read`.",
        "",
    ]
    for judgement in chosen:
        lines += [
            f"## {judgement['case_id']}, ход {judgement['turn']}",
            "",
            f"Вопрос: {judgement['question']}",
            "",
            f"Ответ: {judgement['answer']}",
            "",
            _said(judgement),
            "",
            "---",
            "",
        ]
    lines += [
        "## Таблица",
        "",
        "| id | groundedness (supported / partial / unsupported) | helpfulness (1–5) |"
        " примечание |",
        "|---|---|---|---|",
    ]
    lines += [f"| {j['case_id']}#{j['turn']} |  |  |  |" for j in chosen]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(chosen)


def _said(judgement: dict[str, Any]) -> str:
    verdict = VERDICT.get(judgement.get("groundedness") or "", "не оценил")
    claims = "".join(f" «{claim}»;" for claim in judgement.get("unsupported", []))
    score = judgement.get("helpfulness")
    useful = f"полезность {score}" if score is not None else "полезность не оценена"
    return f"Судья: {verdict};{claims} {useful}" + (
        f" — {judgement['comment']}" if judgement.get("comment") else ""
    )


def read_sample(path: Path = SAMPLE) -> dict[str, dict[str, Any]]:
    """Что вписано — по ответу, к которому оно относится: `{case#turn: {verdict, score, note}}`."""
    filled: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return filled
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        if len(cells) != 4 or "#" not in cells[0]:
            continue
        verdict = cells[1].casefold()
        score = cells[2]
        found = verdict in VERDICTS or score or cells[3]
        # Строка, оставшаяся пустой, ничего не говорит: её выписали, но не заполнили.
        if not found:
            continue
        filled[cells[0]] = {
            "groundedness": verdict if verdict in VERDICTS else "",
            "helpfulness": int(score) if score.isdigit() and 1 <= int(score) <= 5 else None,
            "note": cells[3],
        }
    return filled


def _plain(judgements: Sequence[Judgement | dict[str, Any]]) -> list[dict[str, Any]]:
    """Вердикты в том виде, как их держит файл, — свежие или прочитанные обратно."""
    return [
        asdict(judgement) if isinstance(judgement, Judgement) else judgement
        for judgement in judgements
    ]


def agreement(
    judgements: Sequence[Judgement | dict[str, Any]], filled: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Как часто судья и человек говорили одно и то же — по ответам, которые проверил человек."""
    checked = [
        (judgement, filled[f"{judgement['case_id']}#{judgement['turn']}"])
        for judgement in _plain(judgements)
        if f"{judgement['case_id']}#{judgement['turn']}" in filled
    ]
    verdicts = [
        (judgement["groundedness"], human["groundedness"])
        for judgement, human in checked
        if judgement.get("groundedness") and human["groundedness"]
    ]
    scores = [
        (judgement["helpfulness"], human["helpfulness"])
        for judgement, human in checked
        if judgement.get("helpfulness") is not None and human["helpfulness"] is not None
    ]
    alike = sum(judge == human for judge, human in verdicts)
    return {
        "of": len(checked),
        "verdicts_of": len(verdicts),
        "agreement": round(alike / len(verdicts), 4) if verdicts else 0.0,
        "kappa": _kappa(verdicts),
        "helpfulness_error": (
            round(fmean(abs(judge - human) for judge, human in scores), 2) if scores else None
        ),
        "scores_of": len(scores),
    }


def _kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Совпадение сверх того, что дала бы одна случайность, при тех же краевых суммах. 1 — всегда
    одинаково. `None`, когда не определено: не с чем сравнивать вердикты или все они одного рода."""
    if not pairs:
        return None
    seen = sorted({said for pair in pairs for said in pair})
    expected = (
        sum(
            Counter(first for first, _ in pairs)[said]
            * Counter(second for _, second in pairs)[said]
            for said in seen
        )
        / len(pairs) ** 2
    )
    if expected == 1.0:
        return None
    alike = sum(first == second for first, second in pairs) / len(pairs)
    return round((alike - expected) / (1 - expected), 2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.review", description=__doc__.split("\n\n")[0])
    parser.add_argument("run", help="the run the sample is taken from, or read back into")
    parser.add_argument("--size", type=int, default=SAMPLED, help="how many answers to hold")
    parser.add_argument("--read", action="store_true", help="read the filled sample, not write it")
    parser.add_argument("--sample", type=Path, default=SAMPLE, help="where the sample is")
    args = parser.parse_args(argv)
    try:
        run = load(args.run, OUT)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2
    if not args.read:
        count = write_sample(run, args.sample)
        print("no judged answers in this run" if not count else f"{count} answers in {args.sample}")
        return 0 if count else 1
    review = agreement(run["judgements"], read_sample(args.sample))
    if not review["of"]:
        print(f"nothing filled in under {args.sample}", file=sys.stderr)
        return 1
    run["review"] = review
    directory = OUT / args.run
    (directory / "review.json").write_text(
        json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (directory / "report.md").write_text(report(run), encoding="utf-8")
    print(
        f"{review['of']} answers checked; verdicts agreed in {pct(review['agreement'])},"
        f" {kappa_text(review)}; the report of `{args.run}` now holds the comparison"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
