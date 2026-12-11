"""The agents of a variant: its models behind its roles, its versions of its prompts."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import pytest

from app.config import Settings
from app.integrations.tools import SupportTools
from app.llm.fake import FakeLlm
from app.orchestrator.runtime import ReleaseError, Runtime
from app.orchestrator.state import Release
from app.prompts import PromptRegistry
from app.rag.embeddings import FakeEmbedder
from app.state.db import Database
from app.state.repositories import Store

type MakeRuntime = Callable[..., Runtime]

CLASSIFY = "router.classify"
TEXT = "Как вернуть товар?"
LOCAL = "qwen3:4b"


def write(directory: Path, name: str, body: str) -> None:
    (directory / name).write_text(body, encoding="utf-8")


@pytest.fixture
def registry(tmp_path: Path) -> PromptRegistry:
    write(tmp_path, "classify.v1.md", f"---\nid: {CLASSIFY}\nversion: 1\n---\nстарая\n")
    write(tmp_path, "classify.v2.md", f"---\nid: {CLASSIFY}\nversion: 2\n---\nновая\n")
    return PromptRegistry(tmp_path)


@pytest.fixture
async def make_runtime(registry: PromptRegistry) -> AsyncIterator:
    """A runtime over the two prompt versions, with a local model the variants may name."""
    made: list[SupportTools] = []

    def make(llm: FakeLlm, *, local: str | None = LOCAL) -> Runtime:
        tools = SupportTools("http://localhost:8001", "http://localhost:8002")
        made.append(tools)
        db = Database.connect("postgresql+psycopg://u:p@localhost:5432/unused")
        return Runtime(
            settings=Settings(_env_file=None, environment="test", local_small_model=local),
            llm=llm,
            tools=tools,
            embedder=FakeEmbedder(),
            db=db,
            store=Store(db),
            prompts=registry,
        )

    yield make
    for tools in made:
        await tools.close()


def scripted() -> FakeLlm:
    return FakeLlm().decides("router", {"intent": "faq", "confidence": 0.9})


async def test_a_variant_that_names_nothing_gets_the_agents_of_every_conversation(
    make_runtime: MakeRuntime,
) -> None:
    runtime = make_runtime(FakeLlm())

    assert runtime.agents(Release()) is runtime.agents(Release(variant="candidate"))


async def test_a_variant_puts_its_model_behind_the_role_it_names(
    make_runtime: MakeRuntime,
) -> None:
    llm = scripted()
    runtime = make_runtime(llm)
    agents = runtime.agents(Release(variant="local-router", models={"router": "local"}))

    await agents.router.classify(TEXT, [])

    assert [(call.role, call.model) for call in llm.calls] == [("router", LOCAL)]
    # The roles the variant does not name keep the models they had.
    assert agents.knowledge._llm.model_for("answer") == llm.model_for("answer")
    assert agents.action._llm.model_for("slot") == llm.model_for("slot")


async def test_a_variant_renders_its_own_version_of_a_prompt(make_runtime: MakeRuntime) -> None:
    llm = scripted()
    runtime = make_runtime(llm)

    await runtime.agents(Release(prompts={CLASSIFY: 1})).router.classify(TEXT, [])
    await runtime.agents(Release()).router.classify(TEXT, [])

    # The variant's version, then the latest one for everybody else.
    assert [request.prompt_id for request in llm.requests] == [f"{CLASSIFY}@1", f"{CLASSIFY}@2"]


async def test_the_agents_of_a_variant_are_built_once(make_runtime: MakeRuntime) -> None:
    runtime = make_runtime(FakeLlm())
    release = Release(models={"router": "local"}, prompts={CLASSIFY: 1})

    assert runtime.agents(release) is runtime.agents(release)


@pytest.mark.parametrize(
    ("release", "complaint"),
    [
        (Release(models={"router": "gpt"}), "calls a model 'gpt'"),
        (Release(models={"speller": "small"}), "no such role"),
        (Release(prompts={CLASSIFY: 7}), "no such prompt: ['router.classify v7']"),
        (Release(prompts={"no.such.prompt": 1}), "no such prompt: ['no.such.prompt v1']"),
    ],
)
async def test_a_variant_naming_what_is_not_there_is_refused_before_a_turn(
    make_runtime: MakeRuntime, release: Release, complaint: str
) -> None:
    runtime = make_runtime(FakeLlm())

    with pytest.raises(ReleaseError, match=re.escape(complaint)):
        runtime.agents(release)


async def test_a_local_model_is_a_name_only_when_the_settings_have_one(
    make_runtime: MakeRuntime,
) -> None:
    runtime = make_runtime(FakeLlm(), local=None)

    with pytest.raises(ReleaseError, match="calls a model 'local'"):
        runtime.agents(Release(models={"router": "local"}))
