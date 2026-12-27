"""Canary поверх настоящей статистики и флагов: что он читает и что пишет откат."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from app.rollout.canary import Canary
from app.rollout.flags import CANDIDATE
from app.rollout.releases import Releases
from app.state.repositories import TurnRecord
from tests.integration.orchestrator.conftest import Harness

pytestmark = pytest.mark.integration

ALL = {"variant": "candidate", "traffic_pct": 100}


async def lived(harness: Harness, variant: str, outcomes: list[str], *, at: datetime) -> None:
    """Ходы, которые шли на варианте: по строке статистики на каждый, по порядку."""
    for number, outcome in enumerate(outcomes, start=1):
        await harness.store.record_turn(
            TurnRecord(
                conversation_id=harness.conversation.id,
                scenario_id=f"{variant}-{number}",
                turn_no=number,
                variant=variant,
                outcome=outcome,
                latency_ms=100,
                now=at + timedelta(milliseconds=number),
            )
        )


async def test_the_canary_rolls_the_candidate_back_when_it_does_worse(
    releases: Releases, harness: Harness
) -> None:
    await releases.set_flag(CANDIDATE, ALL, by="admin")
    now = datetime.now(tz=UTC)
    await lived(harness, "stable", ["answered"] * 45 + ["clarified"] * 5, at=now)
    await lived(harness, "candidate", ["answered"] * 25 + ["escalated"] * 25, at=now)

    look = await Canary(harness.db, releases).check()

    assert look is not None and look.verdict == "rolled_back"
    assert look.reason == "success 50% against 90% of the stable variant"
    assert (look.candidate.turns, look.stable.turns) == (50, 50)
    # Что делает откат: кандидат не достаётся никому, а журнал объясняет почему.
    assert {await releases.for_new(uuid4()) for _ in range(10)} == {"stable"}
    (newest, _) = await harness.store.rollout_events()
    assert newest["kind"] == "rollback"
    assert newest["detail"] == {
        "key": "candidate",
        "value": {"variant": "candidate", "traffic_pct": 0, "raised_at": None},
        "target": "variant",
        "reason": "success 50% against 90% of the stable variant",
        "figures": {
            "candidate": {"variant": "candidate", "turns": 50, "success": 0.5, "escalations": 0.5},
            "stable": {"variant": "stable", "turns": 50, "success": 0.9, "escalations": 0.0},
        },
        "by": "canary",
    }


async def test_turns_from_before_the_candidate_was_raised_are_not_counted(
    releases: Releases, harness: Harness
) -> None:
    await releases.set_flag(CANDIDATE, ALL, by="admin")
    flags = await releases.flags.all()
    assert flags.candidate.raised_at is not None
    before = flags.candidate.raised_at - timedelta(hours=1)
    await lived(harness, "stable", ["answered"] * 50, at=before)
    await lived(harness, "candidate", ["escalated"] * 50, at=before)

    look = await Canary(harness.db, releases).check()

    # Каким бы плохим он ни был, это было другое внедрение: текущее ещё не измерено.
    assert look is not None and look.verdict == "few_turns"
    assert (look.candidate.turns, look.stable.turns) == (0, 0)
    assert [entry["kind"] for entry in await harness.store.rollout_events()] == ["flag_set"]


async def test_one_look_reads_no_more_than_the_last_turns_of_the_window(
    releases: Releases, harness: Harness
) -> None:
    await releases.set_flag(CANDIDATE, ALL, by="admin")
    now = datetime.now(tz=UTC)
    # Кандидат начал плохо и выправился: читаются только его последние ходы.
    await lived(harness, "candidate", ["escalated"] * 50 + ["answered"] * 50, at=now)
    await lived(harness, "stable", ["answered"] * 50, at=now + timedelta(seconds=1))

    look = await Canary(harness.db, releases).check()

    assert look is not None and look.verdict == "serving"
    assert (look.candidate.turns, look.candidate.success) == (50, 1.0)


async def test_with_no_candidate_in_service_there_is_nothing_to_look_at(
    releases: Releases, harness: Harness
) -> None:
    assert await Canary(harness.db, releases).check() is None


async def test_the_watch_looks_again_and_again_and_stops_when_asked(
    releases: Releases, harness: Harness
) -> None:
    await releases.set_flag(CANDIDATE, ALL, by="admin")
    now = datetime.now(tz=UTC)
    await lived(harness, "stable", ["answered"] * 50, at=now)
    await lived(harness, "candidate", ["escalated"] * 50, at=now)
    canary = Canary(harness.db, releases, every=timedelta(seconds=0.01))
    stop = asyncio.Event()
    watching = asyncio.create_task(canary.watch(stop))
    try:
        for _ in range(200):
            if canary.last is not None:
                break
            await asyncio.sleep(0.02)
    finally:
        stop.set()
        await asyncio.wait_for(watching, timeout=5)

    # Он откатил кандидата один раз, и смотреть стало больше не на что.
    assert canary.last is not None and canary.last.verdict == "rolled_back"
    rollbacks = [
        entry for entry in await harness.store.rollout_events() if entry["kind"] == "rollback"
    ]
    assert len(rollbacks) == 1
