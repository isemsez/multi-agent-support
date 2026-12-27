"""Значения, которые может держать флаг, и когда поднятая доля трафика начинает считаться."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.rollout.flags import (
    CANDIDATE,
    PROMPTS,
    SHADOW,
    Candidate,
    FlagError,
    Flags,
    ReleaseFlags,
    Shadow,
)
from app.state.db import Database

START = datetime(2026, 12, 11, 12, tzinfo=UTC)
RAISED_AT = START.isoformat()


def service(clock: list[datetime]) -> ReleaseFlags:
    db = Database.connect("postgresql+psycopg://u:p@localhost:5432/unused")
    return ReleaseFlags(db, now=lambda: clock[0])


def off() -> Flags:
    return Flags(Candidate(variant="candidate", traffic_pct=0), Shadow())


def test_a_share_raised_from_zero_is_counted_from_that_moment() -> None:
    clock = [START]

    raised = service(clock).clean(CANDIDATE, {"traffic_pct": 20}, current=off())

    assert raised == {"variant": "candidate", "traffic_pct": 20, "raised_at": RAISED_AT}


def test_a_moved_share_keeps_the_moment_and_another_variant_starts_a_new_one() -> None:
    clock = [START + timedelta(hours=1)]
    current = Flags(Candidate(variant="candidate", traffic_pct=20, raised_at=START), Shadow())
    service_ = service(clock)

    moved = service_.clean(CANDIDATE, {"traffic_pct": 50}, current=current)
    replaced = service_.clean(CANDIDATE, {"variant": "candidate-2"}, current=current)

    assert moved["raised_at"] == RAISED_AT
    assert replaced["raised_at"] == clock[0].isoformat()


def test_a_share_brought_to_zero_is_forgotten() -> None:
    clock = [START + timedelta(hours=1)]
    current = Flags(Candidate(variant="candidate", traffic_pct=20, raised_at=START), Shadow())

    stopped = service(clock).clean(CANDIDATE, {"traffic_pct": 0}, current=current)

    assert stopped["raised_at"] is None


@pytest.mark.parametrize(
    ("key", "value", "complaint"),
    [
        (CANDIDATE, {"traffic_pct": 101}, "traffic_pct"),
        (CANDIDATE, {"variant": ""}, "variant"),
        (SHADOW, {"enabled": "maybe"}, "enabled"),
        (PROMPTS, {"knowledge.answer": "two"}, "knowledge.answer"),
        ("nope", {}, "no flag 'nope'"),
    ],
)
def test_a_value_the_flag_cannot_hold_is_refused_and_says_which(
    key: str, value: dict[str, object], complaint: str
) -> None:
    with pytest.raises(FlagError, match=complaint):
        service([START]).clean(key, value, current=off())  # type: ignore[arg-type]


def test_what_is_not_sent_keeps_its_value_and_null_unpins_a_prompt() -> None:
    """Если назвать другой вариант, не послав его
    долю, он не должен запереться на нуле процентов."""
    current = Flags(
        Candidate(variant="candidate-2", traffic_pct=40, raised_at=START),
        Shadow(enabled=True),
        {"router.classify": 1},
    )
    service_ = service([START])

    kept = service_.clean(CANDIDATE, {}, current=current)
    assert (kept["variant"], kept["traffic_pct"]) == ("candidate-2", 40)
    assert service_.clean(SHADOW, {}, current=current) == {"enabled": True, "variant": "candidate"}
    unpinned = service_.clean(
        PROMPTS, {"knowledge.answer": 2, "router.classify": None}, current=current
    )
    assert unpinned == {"knowledge.answer": 2}


def test_a_flag_changed_leaves_the_others_as_they_are() -> None:
    current = Flags(Candidate(variant="candidate", traffic_pct=10), Shadow())

    changed = current.changed(SHADOW, {"enabled": True})

    assert changed.shadow.enabled is True
    assert changed.candidate == current.candidate


def test_the_stable_variant_is_never_a_candidate() -> None:
    assert Flags(Candidate(variant="candidate", traffic_pct=0), Shadow()).candidate_live is False
    assert Flags(Candidate(variant="stable", traffic_pct=100), Shadow()).candidate_live is False
    assert Flags(Candidate(variant="candidate", traffic_pct=1), Shadow()).candidate_live is True
