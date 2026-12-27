"""Сравнивает два прогона кейс за кейсом и говорит,
    какие различия могла бы дать одна лишь случайность.

    python -m evals.compare stable-20261211-120000 no-rag-20261211-121500

Оба прогона читаются из `evals/out/<name>/results.json`, и сравниваются только
    кейсы, которые были в обоих. Каждое различие снабжается интервалом, который даёт
    бутстреп. Если интервал накрывает нуль, по этой цифре прогоны не различаются, как
    бы ни выглядели числа. На ста кейсах один кейс — целый процентный пункт из ста.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Any

from evals.metrics import bootstrap, escalation_facts, quantile, survival
from evals.record import CaseResult
from evals.report import ARM, CHECK, FAMILY, UNMEASURED, counted, money, pct

OUT = Path(__file__).parent / "out"
#: Типографский минус, а не дефис с клавиатуры.
MINUS = "\u2212"

#: Во что сводятся кейсы прогона: одно число на кейс, на ход или на заданный вопрос.
Pick = Callable[[Sequence[CaseResult]], Sequence[float]]


def load(name: str, out: Path = OUT) -> dict[str, Any]:
    """Прогон в том виде, в каком он записан в свой файл."""
    path = out / name / "results.json"
    if not path.is_file():
        raise FileNotFoundError(f"no run named {name!r} under {out}")
    return json.loads(path.read_text(encoding="utf-8"))


def against(
    first: Sequence[float], second: Sequence[float], *, spread: bool = False
) -> dict[str, Any]:
    """Две выборки рядом: их средние и различие с интервалом, в котором оно может оказаться."""
    figure: dict[str, Any] = {
        "difference": bootstrap(first, second),
        "first_of": len(first),
        "second_of": len(second),
        "first": round(fmean(first), 6) if first else None,
        "second": round(fmean(second), 6) if second else None,
    }
    if spread:
        for side, values in (("first", first), ("second", second)):
            figure[f"{side}_p50"] = quantile(values, 0.5)
            figure[f"{side}_p95"] = quantile(values, 0.95)
    return figure


def compare(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Всё, что два прогона говорят друг против друга, по кейсам, которые были в обоих."""
    one, two = _cases(first), _cases(second)
    common = sorted(set(one) & set(two))
    mine = [one[case] for case in common]
    theirs = [two[case] for case in common]

    def both(pick: Pick, **options: Any) -> dict[str, Any]:
        return against(pick(mine), pick(theirs), **options)

    names = sorted({check.name for result in [*mine, *theirs] for check in result.checks})
    return {
        "first": _named(first),
        "second": _named(second),
        "common": len(common),
        "only_first": len(set(one) - set(two)),
        "only_second": len(set(two) - set(one)),
        "cases": both(_passed),
        "families": {
            family: both(partial(_passed_in, family=family))
            for family in sorted({result.family for result in mine})
        },
        "checks": {name: both(partial(_checks, name=name)) for name in names},
        "precision": _facts(*[escalation_facts(side)[0] for side in (mine, theirs)]),
        "recall": _facts(*[escalation_facts(side)[1] for side in (mine, theirs)]),
        "survival": _facts(survival(mine), survival(theirs)),
        "grounded": _judged(first, second, common, "groundedness"),
        "helpfulness": _judged(first, second, common, "helpfulness"),
        "latency": {
            "turn_ms": both(partial(_turned, field="latency_ms"), spread=True),
            "first_visible_ms": both(partial(_turned, field="ttfb_ms"), spread=True),
        },
        "cost": both(_cost),
        "flips": {
            "better": [case for case in common if one[case].passed and not two[case].passed],
            "worse": [case for case in common if two[case].passed and not one[case].passed],
        },
    }


def _cases(run: dict[str, Any]) -> dict[str, CaseResult]:
    return {result["id"]: CaseResult.from_dict(result) for result in run["results"]}


def _named(run: dict[str, Any]) -> dict[str, Any]:
    turns = [turn for result in run["results"] for turn in result["turns"]]
    return {
        "name": run["run"]["name"],
        "arm": run["arm"]["name"],
        "what": run["arm"]["what"],
        "commit": run["run"]["commit"],
        "per_resolved": run["figures"]["cost"]["per_resolved_usd"],
        #: Ходы, на которые ответил кэш повторов: модельного
        #: времени они не тратят и исключаются из задержки.
        "replayed": sum(turn.get("cached_calls", 0) > 0 for turn in turns),
    }


def _passed(results: Sequence[CaseResult]) -> list[float]:
    return [float(result.passed) for result in results]


def _passed_in(results: Sequence[CaseResult], family: str) -> list[float]:
    return _passed([result for result in results if result.family == family])


def _checks(results: Sequence[CaseResult], name: str) -> list[float]:
    """Как каждый кейс ответил на один вопрос. Кейс, которому вопрос не задавался, исключается."""
    return [
        float(check.passed is True)
        for result in results
        for check in result.checks
        if check.name == name and check.passed is not None
    ]


def _turned(results: Sequence[CaseResult], field: str) -> list[float]:
    """Время хода, при котором модель вызывалась;
    ход с ответом из кэша повторов времени не тратил."""
    return [
        float(getattr(turn, field))
        for result in results
        for turn in result.turns
        if not turn.replayed and getattr(turn, field)
    ]


def _cost(results: Sequence[CaseResult]) -> list[float]:
    return [turn.cost_usd for result in results for turn in result.turns]


def _facts(first: Sequence[bool], second: Sequence[bool]) -> dict[str, Any]:
    return against([float(yes) for yes in first], [float(yes) for yes in second])


def _judged(
    first: dict[str, Any], second: dict[str, Any], common: Sequence[str], about: str
) -> dict[str, Any]:
    """Что судья сказал в каждом прогоне об ответах, которые он судил в обоих.
    Обоснованность читается как да или нет — обоснован или нет; полезность — как её оценка."""
    wanted = set(common)

    def scores(run: dict[str, Any]) -> list[float]:
        verdicts = [
            judgement
            for judgement in run.get("judgements", [])
            if judgement["case_id"] in wanted and judgement.get(about) is not None
        ]
        if about == "groundedness":
            return [float(judgement["groundedness"] == "supported") for judgement in verdicts]
        return [float(judgement[about]) for judgement in verdicts]

    return against(scores(first), scores(second))


def render(comparison: dict[str, Any]) -> str:
    first, second = comparison["first"], comparison["second"]
    apart = comparison["only_first"] or comparison["only_second"]
    out = [
        f"# Сравнение: {first['arm']} и {second['arm']}",
        "",
        _run_line("Первый", first),
        _run_line("Второй", second),
        f"Сравниваются общие диалоги: {comparison['common']}"
        + (
            f"; только в первом — {comparison['only_first']}, только во втором — "
            f"{comparison['only_second']}."
            if apart
            else "."
        ),
        "",
        "Разница — первый минус второй; её интервал — бутстреп. Пока интервал держит ноль, прогоны "
        "не различимы по этой величине на этой выборке.",
        "",
    ]
    out += _table(
        "Диалоги",
        [
            ("Доля диалогов, прошедших все свои проверки", comparison["cases"], "share"),
            *(
                (FAMILY.get(family, family), figure, "share")
                for family, figure in comparison["families"].items()
            ),
        ],
    )
    out += _table(
        "Проверки",
        [(CHECK.get(name, name), figure, "share") for name, figure in comparison["checks"].items()]
        + [
            ("Точность эскалации", comparison["precision"], "share"),
            ("Полнота эскалации", comparison["recall"], "share"),
            ("Сбои без падения диалога", comparison["survival"], "share"),
        ],
    )
    out += _table(
        "Задержки и цена",
        [
            ("Задержка хода", comparison["latency"]["turn_ms"], "ms"),
            ("До первого видимого ответа", comparison["latency"]["first_visible_ms"], "ms"),
            ("Цена хода", comparison["cost"], "usd"),
        ],
    )
    out += _table(
        "Судья",
        [
            ("Обоснованность ответов", comparison["grounded"], "share"),
            ("Полезность (1–5)", comparison["helpfulness"], "score"),
        ],
    )
    out += _per_resolved(first, second)
    out += _flips(comparison["flips"])
    return "\n".join(out).rstrip() + "\n"


def _run_line(which: str, run: dict[str, Any]) -> str:
    commit = run["commit"] or "неизвестен"
    what = ARM.get(run["arm"], run["what"])
    replayed = (
        f"; из кэша повторов — {counted(run['replayed'], 'ход', 'хода', 'ходов')},"
        " их задержка не сравнивается"
        if run["replayed"]
        else ""
    )
    return f"{which} прогон — `{run['name']}`: {what}; коммит {commit}{replayed}."


def _table(title: str, rows: Sequence[tuple[str, dict[str, Any], str]]) -> list[str]:
    out = [
        f"## {title}",
        "",
        "| Величина | Первый | Второй | Разница | Интервал 95 % | Различимы |",
        "|---|---|---|---|---|---|",
    ]
    for label, figure, kind in rows:
        difference, rests, sure = _difference(figure, kind)
        out.append(
            f"| {label} | {_cell(figure, 'first', kind)} | {_cell(figure, 'second', kind)} |"
            f" {difference} | {rests} | {sure} |"
        )
    return [*out, ""]


def _cell(figure: dict[str, Any], side: str, kind: str) -> str:
    value = figure[side]
    if value is None:
        return UNMEASURED
    of = figure[f"{side}_of"]
    if kind == "share":
        return f"{pct(value)} ({round(value * of)} из {of})"
    if kind == "ms":
        return (
            f"среднее {_ms(value)}; p50 {_ms(figure[f'{side}_p50'])};"
            f" p95 {_ms(figure[f'{side}_p95'])} (n = {of})"
        )
    if kind == "usd":
        return f"${value:.4f} (n = {of})"
    return f"{value:.2f} (n = {of})"


def _difference(figure: dict[str, Any], kind: str) -> tuple[str, str, str]:
    difference = figure["difference"]
    if difference is None:
        return UNMEASURED, UNMEASURED, UNMEASURED
    low, high = difference["interval"]
    sure = "да" if difference["sure"] else "нет"
    return (
        _signed(difference["difference"], kind),
        f"{_signed(low, kind)} … {_signed(high, kind)}",
        sure,
    )


def _signed(value: float, kind: str) -> str:
    sign = "+" if value > 0 else ""
    if kind == "share":
        return f"{sign}{value * 100:.1f} п. п.".replace("-", MINUS)
    if kind == "ms":
        return f"{sign}{_ms(value)}"
    if kind == "usd":
        return f"{sign}${value:.4f}".replace("-", MINUS)
    return f"{sign}{value:.2f}".replace("-", MINUS)


def _ms(milliseconds: float | None) -> str:
    """Время, как его считают ходы: миллисекунды, цифры собраны по разрядам."""
    if milliseconds is None:
        return UNMEASURED
    return f"{milliseconds:,.0f}\u202fмс".replace(",", "\u202f").replace("-", MINUS)


def _per_resolved(first: dict[str, Any], second: dict[str, Any]) -> list[str]:
    """Цель — сравнение: цена разрешённого диалога против руки, которая всегда
    спрашивает большую модель. Здесь два прогона стоят рядом — каждый мерил сам себя."""
    lines = [
        "## Цена решённого диалога",
        "",
        f"- Первый: {money(first['per_resolved'])}; второй: {money(second['per_resolved'])}.",
        "- Цель — ниже, чем у руки `large-always`; сравните с её прогоном тем же способом.",
        "",
    ]
    return lines


def _flips(flips: dict[str, list[str]]) -> list[str]:
    if not flips["better"] and not flips["worse"]:
        return []
    better = ", ".join(f"`{case}`" for case in flips["better"]) or "нет"
    worse = ", ".join(f"`{case}`" for case in flips["worse"]) or "нет"
    return [
        "## Где прогоны разошлись",
        "",
        f"- Прошло в первом, не прошло во втором: {better}.",
        f"- Прошло во втором, не прошло в первом: {worse}.",
        "",
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.compare", description=__doc__.split("\n\n")[0])
    parser.add_argument("first", help="the run to read first: a folder under evals/out")
    parser.add_argument("second", help="the run it is compared with")
    parser.add_argument("--out", type=Path, default=OUT, help="where the runs are")
    args = parser.parse_args(argv)
    try:
        text = render(compare(load(args.first, args.out), load(args.second, args.out)))
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2
    path = args.out / f"{args.first}-vs-{args.second}.md"
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"written to {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
