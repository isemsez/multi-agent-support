"""Что может заключить один взгляд на трафик и чего не может."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from app.rollout.canary import Canary, chance, figures, judge
from app.state.db import Database


def of(variant: str, *counts: tuple[str, int]) -> Any:
    """Показатели варианта, который прогнал по столько ходов каждого исхода, сколько задано."""
    outcomes = [outcome for outcome, count in counts for _ in range(count)]
    return figures(variant, outcomes)


def test_nothing_is_concluded_before_each_side_ran_enough_turns() -> None:
    bad = of("candidate", ("escalated", 19))
    good = of("stable", ("answered", 50))

    assert judge(bad, good) == ("few_turns", None)
    # Как бы ни был хорош кандидат, ходов слишком мало: та же защита удерживает вывод и для него.
    assert judge(replace(good, variant="candidate"), bad) == ("few_turns", None)


def test_a_candidate_that_does_as_well_or_better_goes_on_serving() -> None:
    stable = of("stable", ("answered", 18), ("escalated", 2))

    same = of("candidate", ("action_created", 18), ("escalated", 2))
    better = of("candidate", ("answered", 20))

    assert judge(same, stable) == ("serving", None)
    assert judge(better, stable) == ("serving", None)


def test_a_candidate_that_does_worse_beyond_what_chance_explains_is_rolled_back() -> None:
    stable = of("stable", ("answered", 45), ("clarified", 5))
    candidate = of("candidate", ("answered", 25), ("escalated", 25))

    verdict, reason = judge(candidate, stable)

    assert verdict == "rolled_back"
    assert reason == "success 50% against 90% of the stable variant"


def test_a_gap_that_chance_explains_is_not_held_against_the_candidate() -> None:
    """Десять из ста при двадцати ходах у каждого: разница в два хода."""
    stable = of("stable", ("answered", 17), ("declined", 3))
    candidate = of("candidate", ("answered", 15), ("declined", 5))

    assert stable.success - candidate.success == pytest.approx(0.10)
    assert judge(candidate, stable) == ("serving", None)


def test_a_candidate_that_hands_over_to_a_person_more_often_is_rolled_back() -> None:
    stable = of("stable", ("answered", 35), ("declined", 15))
    candidate = of("candidate", ("answered", 35), ("escalated", 15))

    verdict, reason = judge(candidate, stable)

    assert verdict == "rolled_back"
    assert reason == "escalations 30% against 0% of the stable variant"


def test_how_likely_a_gap_is_put_down_to_chance() -> None:
    # Доли одинаковы: шансы равны, разрыв — дело случая. Без ходов на одной стороне — тем более.
    assert chance(10, 20, 10, 20) == pytest.approx(0.5)
    assert chance(0, 0, 0, 20) == 1.0
    # Всё или ничего с обеих сторон: случайности совсем нет места.
    assert chance(20, 20, 20, 20) == 1.0
    assert chance(20, 20, 0, 20) < 1e-9
    # Двадцать пять из ста при пятидесяти ходах у каждого: не случайность.
    assert chance(40, 50, 28, 50) < 0.05
    assert chance(45, 50, 25, 50) < 0.001


async def _refuse() -> Any:
    raise RuntimeError("storage away")


async def test_a_watch_survives_a_look_that_fails(logged: Any) -> None:
    # Сервис релизов, которому нельзя задать вопрос: каждая
    # попытка терпит неудачу, а наблюдение продолжается.
    blind = SimpleNamespace(flags=SimpleNamespace(all=_refuse))
    canary = Canary(
        Database.connect("postgresql+psycopg://u:p@localhost:5432/unused"),
        blind,  # type: ignore[arg-type]
    )
    stop = asyncio.Event()
    watching = asyncio.create_task(canary.watch(stop))
    try:
        for _ in range(100):
            await asyncio.sleep(0.02)
            if any(line["event"] == "canary.failed" for line in logged.read()):
                break
        assert not watching.done()
    finally:
        stop.set()
        await asyncio.wait_for(watching, timeout=5)
