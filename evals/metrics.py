"""Цифры прогона: доли с интервалом Уилсона, квантили и бутстреп.

Доля без интервала говорит больше, чем знает: на сорока кейсах один кейс — два с половиной
процентных пункта из ста. Каждая доля здесь приводится с тем, на чём основана, и с интервалом,
который допускает. Различие двух прогонов идёт с интервалом, который даёт бутстреп.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import fmean
from typing import Any

from evals.record import CaseResult, Judgement

#: Девяносто пять из ста.
Z = 1.96
RESOLVED = frozenset({"answered", "action_created"})


def wilson(successes: int, total: int, z: float = Z) -> tuple[float, float]:
    """Интервал доли. В отличие от простого, он не выдаёт 0 или 100 % за точное значение доли."""
    if total == 0:
        return 0.0, 1.0
    share = successes / total
    z2 = z * z
    centre = (share + z2 / (2 * total)) / (1 + z2 / total)
    spread = z * math.sqrt(share * (1 - share) / total + z2 / (4 * total * total))
    spread /= 1 + z2 / total
    return max(0.0, centre - spread), min(1.0, centre + spread)


def share(successes: int, total: int) -> dict[str, Any]:
    low, high = wilson(successes, total)
    return {
        "passed": successes,
        "of": total,
        "share": round(successes / total, 4) if total else 0.0,
        "interval": [round(low, 4), round(high, 4)],
    }


def quantile(values: Sequence[float], at: float) -> float | None:
    """Значение `at` по пути вверх — между двумя соседями, если ровно на нём ничего не стоит."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * at
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def spread(values: Sequence[float]) -> dict[str, Any]:
    """Середина, хвост и худшее из списка чисел."""
    if not values:
        return {"of": 0}
    return {
        "of": len(values),
        "mean": round(fmean(values), 1),
        "p50": round(quantile(values, 0.5) or 0.0, 1),
        "p95": round(quantile(values, 0.95) or 0.0, 1),
        "max": round(max(values), 1),
    }


def bootstrap(
    first: Sequence[float], second: Sequence[float], *, draws: int = 10_000, seed: int = 0
) -> dict[str, Any] | None:
    """Различие средних двух выборок — `first` минус `second` — с интервалом,
    который даёт бутстреп. Это то, каким было бы различие, вытяни обе выборки заново."""
    if not first or not second:
        return None
    fate = random.Random(seed)
    differences = []
    for _ in range(draws):
        again_first = fmean(fate.choices(first, k=len(first)))
        again_second = fmean(fate.choices(second, k=len(second)))
        differences.append(again_first - again_second)
    differences.sort()
    low = differences[int(0.025 * (draws - 1))]
    high = differences[int(0.975 * (draws - 1))]
    difference = fmean(first) - fmean(second)
    # Интервал накрывает нуль: различие могла дать одна лишь случайность.
    return {
        "difference": round(difference, 4),
        "interval": [round(low, 4), round(high, 4)],
        "sure": low > 0 or high < 0,
    }


def summarise(
    results: Sequence[CaseResult], judgements: Sequence[Judgement] = ()
) -> dict[str, Any]:
    """Всё, к чему пришёл прогон, — в цифрах, которые говорят, на чём основаны."""
    asked: dict[str, list[bool]] = {}
    for result in results:
        for check in result.checks:
            asked.setdefault(check.name, []).append(check.passed is True)
    turns = [turn for result in results for turn in result.turns]
    # Ход, который кэш повторов ответил лишь отчасти,
    # модельного времени не тратил: исключается из задержки.
    live = [turn for turn in turns if not turn.replayed]
    latencies = [turn.latency_ms for turn in live if turn.latency_ms]
    first_visible = [turn.ttfb_ms for turn in live if turn.ttfb_ms is not None]
    costs = [turn.cost_usd for turn in turns]
    handed, due = escalation_facts(results)
    return {
        "cases": share(sum(result.passed for result in results), len(results)),
        "by_family": {
            family: share(
                sum(result.passed for result in results if result.family == family),
                sum(result.family == family for result in results),
            )
            for family in sorted({result.family for result in results})
        },
        "checks": {name: share(sum(passed), len(passed)) for name, passed in sorted(asked.items())},
        "escalation": {
            "precision": share(*summed(handed)),
            "recall": share(*summed(due)),
        },
        "resolved": _resolved(results),
        "survived": share(*summed(survival(results))),
        "latency": {
            "turn_ms": spread(latencies),
            "first_visible_ms": spread(first_visible),
            #: Ходы, на которые ответил кэш — их нет в задержке выше, — и все ходы, какие были.
            "replayed": sum(turn.replayed for turn in turns),
            "turns": len(turns),
            "by_intent": {
                # Каждый intent, который видел прогон; там,
                # где кэш ответил на все ходы, `of` равен 0.
                intent: spread(
                    [turn.latency_ms for turn in live if turn.intent == intent and turn.latency_ms]
                )
                for intent in sorted({turn.intent for turn in turns if turn.intent is not None})
            },
        },
        "cost": {
            "total_usd": round(sum(costs), 6),
            "per_turn_usd": round(sum(costs) / len(costs), 6) if costs else 0.0,
            "per_resolved_usd": _per_resolved(results),
            "llm_calls": sum(turn.llm_calls for turn in turns),
            "cached_calls": sum(turn.cached_calls for turn in turns),
        },
        "judged": _judged(judgements),
    }


def escalation_facts(results: Sequence[CaseResult]) -> tuple[list[bool], list[bool]]:
    """Два списка из да и нет. Первый — по каждому переданному диалогу:
    надо ли было передавать и по той ли причине, по которой передали.
    Второй — по каждому диалогу, который надо было передать: передан ли он."""
    ended = [(result, result.last) for result in results if result.last is not None]
    return (
        [
            "escalated" in result.expect.get("outcome", [])
            and (
                result.expect.get("escalation_reason") is None
                or last.escalation_reason == result.expect["escalation_reason"]
            )
            for result, last in ended
            if last.outcome == "escalated"
        ],
        [
            result.last is not None and result.last.outcome == "escalated"
            for result in results
            if result.expect.get("outcome") == ["escalated"]
        ],
    )


def survival(results: Sequence[CaseResult]) -> list[bool]:
    """По каждому диалогу со сбоем на пути: прошёл ли он без ходов, потерянных из-за сбоя?"""
    return [
        not any(turn.failed for turn in result.turns)
        for result in results
        if "chaos" in result.tags
    ]


def summed(facts: Sequence[bool]) -> tuple[int, int]:
    return sum(facts), len(facts)


def _resolved(results: Sequence[CaseResult]) -> dict[str, Any]:
    """Диалоги, которые бот мог закрыть сам, — и закрыл."""
    could = [result for result in results if RESOLVED & set(result.expect.get("outcome", []))]
    did = [result for result in could if _closes(result)]
    return share(len(did), len(could))


def _closes(result: CaseResult) -> bool:
    """Диалог кончился исходом, который его разрешает, — так, как его кейс допускает."""
    wanted = RESOLVED & set(result.expect.get("outcome", []))
    return result.last is not None and result.last.outcome in wanted


def _per_resolved(results: Sequence[CaseResult]) -> float | None:
    """Сколько в долларах стоило закрыть один диалог, который бот мог закрыть сам."""
    costs = [sum(turn.cost_usd for turn in result.turns) for result in results if _closes(result)]
    return round(fmean(costs), 6) if costs else None


def _judged(judgements: Sequence[Judgement]) -> dict[str, Any]:
    """Что сказал судья. Ответ, который он не смог
    прочесть, считается отдельно и никогда — как хороший."""
    grounded = [judgement.groundedness for judgement in judgements if judgement.groundedness]
    scores = [judgement.helpfulness for judgement in judgements if judgement.helpfulness]
    return {
        "answers": len(judgements),
        "supported": share(sum(verdict == "supported" for verdict in grounded), len(grounded)),
        "partial": sum(verdict == "partial" for verdict in grounded),
        "unsupported": sum(verdict == "unsupported" for verdict in grounded),
        #: Ответы, для которых были документы для сверки, но судья не дал по ним вердикта.
        "unjudged": sum(judgement.unjudged.startswith("groundedness") for judgement in judgements),
        #: Ответы кейсов, которые не называют документов: судье не с чем было сверять.
        "without_documents": sum(
            not judgement.groundedness and not judgement.unjudged for judgement in judgements
        ),
        "helpfulness": round(fmean(scores), 2) if scores else None,
        "helpfulness_of": len(scores),
    }
