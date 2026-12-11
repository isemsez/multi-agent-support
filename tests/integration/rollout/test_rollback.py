"""One command takes a release back: the variant, the prompts, the index of the knowledge base."""

from __future__ import annotations

from uuid import uuid4

import pytest

from app.prompts import PromptRegistry
from app.rag.versions import index_status
from app.rollout.flags import CANDIDATE, PROMPTS, FlagError
from app.rollout.releases import Releases
from app.rollout.rollback import Rollback
from tests.integration.orchestrator.conftest import Harness

pytestmark = pytest.mark.integration

ALL = {"variant": "candidate", "traffic_pct": 100}


async def test_the_variant_goes_back_to_stable_and_the_journal_says_who_asked_and_why(
    releases: Releases, harness: Harness
) -> None:
    await releases.set_flag(CANDIDATE, ALL, by="admin")

    rolled = await Rollback(releases, by="operator").run(
        "variant", "stable", reason="the answers lost their citations"
    )

    assert rolled.to == "stable"
    assert (
        rolled.said == "candidate is out of service: its dialogues run stable from their next turn"
    )
    assert {await releases.for_new(uuid4()) for _ in range(5)} == {"stable"}
    (newest, _) = await harness.store.rollout_events()
    assert newest["kind"] == "rollback"
    assert newest["detail"] == {
        "key": "candidate",
        "value": {"variant": "candidate", "traffic_pct": 0, "raised_at": None},
        "target": "variant",
        "reason": "the answers lost their citations",
        "to": "stable",
        "by": "operator",
    }

    again = await Rollback(releases, by="operator").run("variant", "stable")

    assert "nothing to roll back" in again.said
    assert len(await harness.store.rollout_events()) == 2


async def test_the_prompts_go_back_to_a_version(releases: Releases, harness: Harness) -> None:
    await releases.set_flag(PROMPTS, {"knowledge.answer": 2}, by="admin")
    assert (await releases.of(await harness.saved())).prompts["knowledge.answer"] == 2

    rolled = await Rollback(releases, by="operator").run("prompts", "1", reason="v2 rambles")

    # Every prompt of the repository has a version 1, so every one of them is pinned there.
    assert rolled.said == f"{len(PromptRegistry().ids())} prompts run at version 1"
    assert (await releases.of(await harness.saved())).prompts == dict.fromkeys(
        PromptRegistry().ids(), 1
    )
    (newest, _) = await harness.store.rollout_events()
    assert (newest["kind"], newest["detail"]["target"]) == ("rollback", "prompts")
    assert (newest["detail"]["version"], newest["detail"]["reason"]) == (1, "v2 rambles")


async def test_the_knowledge_base_goes_back_to_a_version_and_on_to_the_previous_one(
    releases: Releases, harness: Harness
) -> None:
    """The knowledge base as shipped keeps the first version of the policy of refunds, next to
    the second one that is in service."""
    rolled = await Rollback(releases, by="operator").run(
        "index", "1", reason="the new wording misleads"
    )

    assert rolled.moved == [("refund_policy", "1")]
    assert rolled.said == "1 document of the knowledge base is served from version 1 again"
    async with harness.db.session() as session:
        serving = {
            (row["doc_id"], row["version"])
            for row in await index_status(session)
            if row["is_active"]
        }
    assert ("refund_policy", "1") in serving
    assert ("refund_policy", "2") not in serving
    (newest,) = await harness.store.rollout_events()
    assert newest["kind"] == "rollback"
    assert newest["detail"] == {
        "target": "index",
        "to": "1",
        "documents": 1,
        "reason": "the new wording misleads",
        "by": "operator",
    }

    # And on from there: each document to the version before the one in service. The documents
    # that have only one version are left alone.
    again = await Rollback(releases, by="operator").run("index", "previous")

    assert again.moved == [("refund_policy", "2")]


async def test_a_rollback_to_what_is_not_there_is_refused_and_nothing_is_written(
    releases: Releases, harness: Harness
) -> None:
    for target, to, complaint in (
        ("prompts", "9", "no prompt has a version 9"),
        ("prompts", "two", "a version, not 'two'"),
        ("variant", "candidate", "goes to stable"),
        ("index", "7", "no document of the knowledge base has a version 7"),
        ("nothing", "x", "no target 'nothing'"),
    ):
        with pytest.raises(FlagError, match=complaint):
            await Rollback(releases, by="operator").run(target, to)

    assert await harness.store.rollout_events() == []
    assert await releases.for_new(uuid4()) == "stable"
