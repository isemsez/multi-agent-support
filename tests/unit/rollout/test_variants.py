"""Release variants: the file as shipped, the share of the traffic, what a variant may name."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from uuid import UUID

import pytest

from app.config import Settings
from app.integrations.tools import SupportTools
from app.llm.fake import FakeLlm
from app.orchestrator.runtime import ReleaseError, Runtime
from app.prompts import PromptRegistry
from app.rag.embeddings import FakeEmbedder
from app.rollout.releases import share
from app.rollout.variants import STABLE, Variants, VariantsError
from app.state.db import Database
from app.state.repositories import Store


@pytest.fixture
async def runtime() -> AsyncIterator[Runtime]:
    """A runtime over the prompts and the settings as they are shipped."""
    tools = SupportTools("http://localhost:8001", "http://localhost:8002")
    db = Database.connect("postgresql+psycopg://u:p@localhost:5432/unused")
    yield Runtime(
        settings=Settings(_env_file=None, environment="test"),
        llm=FakeLlm(),
        tools=tools,
        embedder=FakeEmbedder(),
        db=db,
        store=Store(db),
        prompts=PromptRegistry(),
    )
    await tools.close()


def test_the_shipped_variants_can_all_run_a_turn(runtime: Runtime) -> None:
    variants = Variants.load()

    variants.check(runtime)

    assert {STABLE, "candidate"} <= set(variants.names())


def test_stable_pins_every_prompt_that_has_several_versions() -> None:
    """A version added to the repository must not go live on its own."""
    prompts = PromptRegistry()
    stable = Variants.load().release(STABLE).prompts

    for prompt_id in prompts.ids():
        if len(prompts.versions(prompt_id)) > 1:
            assert prompt_id in stable
        assert stable.get(prompt_id) in [None, *prompts.versions(prompt_id)]


def test_the_candidate_is_stricter_than_what_it_would_replace() -> None:
    variants = Variants.load()
    stable, candidate = variants.release(STABLE), variants.release("candidate")

    assert candidate.human_approval_required is True
    assert stable.human_approval_required is False
    assert candidate.min_relevance > stable.min_relevance
    assert candidate.prompts["knowledge.answer"] > stable.prompts["knowledge.answer"]


def test_the_versions_a_flag_pins_are_laid_over_the_variant() -> None:
    release = Variants.load().release(STABLE, prompts={"knowledge.answer": 2})

    assert release.variant == STABLE
    assert release.prompts["knowledge.answer"] == 2
    # What the flag does not name stays where the variant put it.
    assert release.prompts["router.classify"] == 1


def test_a_file_without_the_stable_variant_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "variants.yaml"
    path.write_text("variants:\n  candidate: {}\n", encoding="utf-8")

    with pytest.raises(VariantsError, match="stable"):
        Variants.load(path)


@pytest.mark.parametrize(
    "models",
    ["{speller: small}", "{router: gpt}"],
)
def test_a_role_or_a_model_nobody_knows_is_refused(tmp_path: Path, models: str) -> None:
    path = tmp_path / "variants.yaml"
    path.write_text(f"variants:\n  stable:\n    models: {models}\n", encoding="utf-8")

    with pytest.raises(VariantsError, match="models"):
        Variants.load(path)


def test_a_variant_naming_what_is_not_there_is_caught_before_a_dialogue_gets_it(
    tmp_path: Path, runtime: Runtime
) -> None:
    path = tmp_path / "variants.yaml"
    path.write_text(
        "variants:\n  stable: {}\n  candidate:\n    prompts: {knowledge.answer: 9}\n"
        "    models: {router: local}\n",
        encoding="utf-8",
    )

    with pytest.raises(ReleaseError, match="no such prompt"):
        Variants.load(path).check(runtime)


def test_the_share_is_fixed_by_the_id_and_spreads_evenly_over_a_hundred() -> None:
    ids = [UUID(int=number) for number in range(5000)]

    shares = [share(conversation_id) for conversation_id in ids]

    assert shares == [share(conversation_id) for conversation_id in ids]
    counted = [shares.count(bucket) for bucket in range(100)]
    # Chi-square over the hundred buckets: 50 expected in each. Below 149 the spread is what
    # chance gives with a probability of 0.999; a lopsided share, or a missing bucket, is not.
    evenness = sum((count - 50) ** 2 / 50 for count in counted)
    assert evenness < 149
