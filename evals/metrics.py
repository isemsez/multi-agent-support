"""Figures of a run: shares with the interval Wilson gives them, quantiles, and a bootstrap.

A share without its interval says more than it knows: with forty cases, one case is two and a
half points in a hundred. Every share here comes with what it rests on and with the interval
it allows; a difference between two runs comes with the interval a bootstrap gives it.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import fmean
from typing import Any

from evals.record import CaseResult, Judgement

#: Ninety-five in a hundred.
Z = 1.96
RESOLVED = frozenset({"answered", "action_created"})


def wilson(successes: int, total: int, z: float = Z) -> tuple[float, float]:
    """The interval of a share. Unlike the plain one, it does not claim certainty at 0 or 100 %."""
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
    """The value `at` of the way up, between its two neighbours where nothing sits exactly there."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * at
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def spread(values: Sequence[float]) -> dict[str, Any]:
    """The middle, the tail and the worst of a list of numbers."""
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
    """The difference of the means of two samples — `first` less `second` — with the interval
    a bootstrap gives it: what the difference would be, were both samples drawn again."""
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
    # The interval straddles zero: chance alone could have made the difference.
    return {
        "difference": round(difference, 4),
        "interval": [round(low, 4), round(high, 4)],
        "sure": low > 0 or high < 0,
    }


def summarise(
    results: Sequence[CaseResult], judgements: Sequence[Judgement] = ()
) -> dict[str, Any]:
    """Everything a run came to, in figures that say what they rest on."""
    asked: dict[str, list[bool]] = {}
    for result in results:
        for check in result.checks:
            asked.setdefault(check.name, []).append(check.passed is True)
    turns = [turn for result in results for turn in result.turns]
    # A turn the replay cache answered in part took no time of the model's: left out of latency.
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
            #: Turns the cache answered, left out of the latency above, and all there were.
            "replayed": sum(turn.replayed for turn in turns),
            "turns": len(turns),
            "by_intent": {
                # Every intent the run saw, at `of` 0 where the cache answered all of its turns.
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
    """Two lists of yes and no. The first, per dialogue handed over: should it have been, and for
    the reason it was? The second, per dialogue that had to be handed over: was it?"""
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
    """Per dialogue with a fault in its way: did it go through with no turn lost to it?"""
    return [
        not any(turn.failed for turn in result.turns)
        for result in results
        if "chaos" in result.tags
    ]


def summed(facts: Sequence[bool]) -> tuple[int, int]:
    return sum(facts), len(facts)


def _resolved(results: Sequence[CaseResult]) -> dict[str, Any]:
    """The dialogues the bot could have closed by itself, and did."""
    could = [result for result in results if RESOLVED & set(result.expect.get("outcome", []))]
    did = [result for result in could if _closes(result)]
    return share(len(did), len(could))


def _closes(result: CaseResult) -> bool:
    """The dialogue ended in an outcome that resolves it, as its case says it could be."""
    wanted = RESOLVED & set(result.expect.get("outcome", []))
    return result.last is not None and result.last.outcome in wanted


def _per_resolved(results: Sequence[CaseResult]) -> float | None:
    """What it cost, in dollars, to close one dialogue the bot could close by itself."""
    costs = [sum(turn.cost_usd for turn in result.turns) for result in results if _closes(result)]
    return round(fmean(costs), 6) if costs else None


def _judged(judgements: Sequence[Judgement]) -> dict[str, Any]:
    """What the judge said. An answer it could not read is counted apart, never as a good one."""
    grounded = [judgement.groundedness for judgement in judgements if judgement.groundedness]
    scores = [judgement.helpfulness for judgement in judgements if judgement.helpfulness]
    return {
        "answers": len(judgements),
        "supported": share(sum(verdict == "supported" for verdict in grounded), len(grounded)),
        "partial": sum(verdict == "partial" for verdict in grounded),
        "unsupported": sum(verdict == "unsupported" for verdict in grounded),
        #: Answers with documents to be judged against, which the judge gave no verdict on.
        "unjudged": sum(judgement.unjudged.startswith("groundedness") for judgement in judgements),
        #: Answers of cases that name no documents: there was nothing to judge against.
        "without_documents": sum(
            not judgement.groundedness and not judgement.unjudged for judgement in judgements
        ),
        "helpfulness": round(fmean(scores), 2) if scores else None,
        "helpfulness_of": len(scores),
    }
