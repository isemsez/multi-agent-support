"""What a conversation runs on: the share of the traffic, the flags, what a rollback does."""

from __future__ import annotations

from uuid import uuid4

import pytest
from redis.asyncio import Redis

from app.orchestrator.events import Event
from app.rollout.flags import CANDIDATE, PROMPTS, FlagError, ReleaseFlags
from app.rollout.releases import Releases
from app.state.db import Database
from app.state.redis import FlagCache
from app.state.repositories import Store
from tests.integration.orchestrator.conftest import (
    REFUND_REASON,
    Harness,
    message_of,
    question_of,
    routes,
)

pytestmark = pytest.mark.integration

ALL = {"variant": "candidate", "traffic_pct": 100}


async def test_without_a_flag_set_every_dialogue_runs_the_stable_variant(
    releases: Releases, harness: Harness
) -> None:
    assert {await releases.for_new(uuid4()) for _ in range(30)} == {"stable"}

    release = await releases.of(await harness.saved())

    assert release.variant == "stable"
    assert release.human_approval_required is False
    # The versions the file pins, not whatever is latest in the repository.
    assert release.prompts["knowledge.answer"] == 1


async def test_the_candidate_gets_the_share_of_new_dialogues_the_flag_gives_it(
    releases: Releases,
) -> None:
    await releases.set_flag(CANDIDATE, ALL, by="admin")
    assert {await releases.for_new(uuid4()) for _ in range(50)} == {"candidate"}

    await releases.set_flag(CANDIDATE, {"traffic_pct": 30}, by="admin")

    drawn = [await releases.for_new(uuid4()) for _ in range(3000)]
    # Thirty in a hundred, give or take what chance adds on three thousand draws.
    assert 0.27 < drawn.count("candidate") / len(drawn) < 0.33


async def test_a_flag_holds_at_once_for_another_process(
    releases: Releases, db: Database, redis_client: Redis
) -> None:
    elsewhere = ReleaseFlags(db, FlagCache(redis_client))
    # The other process has read the flags and cached them.
    assert (await elsewhere.all()).candidate.traffic_pct == 0
    assert await redis_client.exists("flags:cache:candidate")

    await releases.set_flag(CANDIDATE, {"traffic_pct": 50}, by="admin")

    assert (await elsewhere.all()).candidate.traffic_pct == 50


async def test_a_flag_that_never_was_set_holds_its_defaults_and_the_journal_is_empty(
    releases: Releases, harness: Harness
) -> None:
    flags = await releases.flags.all()

    assert flags.candidate.variant == "candidate"
    assert flags.candidate.traffic_pct == 0
    assert flags.shadow.enabled is False
    assert flags.prompts == {}
    assert await harness.store.rollout_events() == []


async def test_a_dialogue_stays_on_the_candidate_while_it_is_in_service_and_leaves_it_on_rollback(
    releases: Releases, harness: Harness
) -> None:
    await releases.set_flag(CANDIDATE, ALL, by="admin")
    conversation = await harness.saved()
    await harness.store.set_variant(conversation.id, "candidate")
    conversation = await harness.saved()

    live = await releases.of(conversation)

    assert live.variant == "candidate"
    assert live.human_approval_required is True
    assert live.prompts["knowledge.answer"] == 2

    stopped = await releases.stop_candidate(by="canary", reason="escalations above the baseline")

    assert stopped["traffic_pct"] == 0
    after = await releases.of(conversation)
    assert (after.variant, after.human_approval_required) == ("stable", False)
    assert after.prompts["knowledge.answer"] == 1
    assert await releases.for_new(uuid4()) == "stable"
    journal = await harness.store.rollout_events()
    assert [entry["kind"] for entry in journal] == ["rollback", "flag_set"]
    assert journal[0]["detail"] == {
        "key": "candidate",
        "value": stopped,
        "target": "variant",
        "reason": "escalations above the baseline",
        "by": "canary",
    }


async def test_a_rollback_reaches_a_dialogue_paused_on_the_candidate(
    releases: Releases, harness: Harness
) -> None:
    """The customer was asked to confirm under the candidate; the yes is read under stable."""
    await releases.set_flag(CANDIDATE, ALL, by="admin")
    routes(harness.llm, "refund")
    harness.llm.decides("slot", {"reason": REFUND_REASON})
    conversation = harness.conversation
    await harness.store.set_variant(conversation.id, "candidate")

    async def turn(text: str) -> list[Event]:
        saved = await harness.saved()
        release = await releases.of(saved)
        events = [event async for event in harness.orchestrator.run(saved, text, release=release)]
        harness.turns.append(events)
        return events

    first = await turn(f"Вернуть товар из заказа ORD-1001, {REFUND_REASON}")
    assert question_of(first)["kind"] == "confirmation"  # type: ignore[index]
    # What the turn ran on is what the statistics say it did.
    assert (await harness.stats())[0]["variant"] == "candidate"

    await releases.stop_candidate(by="admin", reason="operator rolled back")
    second = await turn("Да")

    assert message_of(second).startswith("Возврат")
    assert (await harness.stats())[-1]["variant"] == "stable"
    # Nothing waited for an operator: that is what the candidate asked for, and it was rolled back.
    assert await harness.store.pending_approvals() == []
    assert await harness.refund_allowed() is False


async def test_a_flag_that_could_not_run_a_turn_is_refused_and_nothing_is_written(
    releases: Releases, harness: Harness
) -> None:
    with pytest.raises(FlagError, match="no variant"):
        await releases.set_flag(
            CANDIDATE, {"variant": "no-such-variant", "traffic_pct": 10}, by="x"
        )
    with pytest.raises(FlagError, match="no such version"):
        await releases.set_flag(PROMPTS, {"knowledge.answer": 9}, by="x")
    with pytest.raises(FlagError, match="traffic_pct"):
        await releases.set_flag(CANDIDATE, {"traffic_pct": 101}, by="x")
    with pytest.raises(FlagError, match="no flag"):
        await releases.set_flag("nope", {}, by="x")

    assert (await releases.flags.all()).candidate.traffic_pct == 0
    assert await harness.store.rollout_events() == []


async def test_a_prompt_version_pinned_by_the_flag_moves_the_stable_variant(
    releases: Releases, harness: Harness
) -> None:
    """The rollback of a prompt: the stable variant goes back to the version it ran before."""
    routes(harness.llm, "faq")
    await releases.set_flag(PROMPTS, {"knowledge.answer": 2}, by="admin")

    release = await releases.of(await harness.saved())

    assert release.prompts["knowledge.answer"] == 2
    await releases.set_flag(PROMPTS, {"knowledge.answer": 1}, by="admin")
    assert (await releases.of(await harness.saved())).prompts["knowledge.answer"] == 1


async def test_a_pinned_version_that_left_the_repository_is_skipped_not_obeyed(
    releases: Releases, harness: Harness
) -> None:
    # Written past the API, as a bad hand edit or an old database would be.
    await Store(harness.db).set_flag(
        PROMPTS, {"knowledge.answer": 99}, by="nobody", kind="flag_set", event={}
    )

    release = await releases.of(harness.conversation)

    # The bad row took nothing down: the variant's own version stands.
    assert release.prompts["knowledge.answer"] == 1
    assert release.prompts["router.classify"] == 1
