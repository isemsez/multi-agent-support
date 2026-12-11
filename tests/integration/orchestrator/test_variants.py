"""A turn on a variant: the models and the prompt versions it names are the ones that ran."""

from __future__ import annotations

import pytest

from app.llm.types import ModelSpec
from app.orchestrator.state import Release
from tests.integration.orchestrator.conftest import Harness, routes

pytestmark = pytest.mark.integration


async def test_a_turn_runs_on_the_models_and_prompt_versions_of_its_variant(
    harness: Harness,
) -> None:
    routes(harness.llm, "order_status")
    settings = harness.runtime.settings
    harness.release = Release(
        variant="cheap-router", models={"router": "large", "slot": "small"}, prompts={}
    )

    await harness.send("Где заказ ORD-1001?")

    (row,) = await harness.stats()
    # The variant's model behind the router: the strong one, where every dialogue uses the small.
    assert row["models"] == {"used": [settings.model_large]}
    assert row["prompts"] == {"used": ["router.classify@1"]}
    assert [(call.role, call.model) for call in harness.llm.calls] == [
        ("router", settings.model_large)
    ]
    assert harness.llm.model_for("router") == ModelSpec("fake", "fake-router")


async def test_a_variant_naming_what_is_not_there_fails_the_turn_and_says_so(
    harness: Harness,
) -> None:
    """Refused before any model is asked: the dialogue gets the fallback, not a half-run turn."""
    routes(harness.llm, "order_status")
    harness.release = Release(variant="broken", models={"router": "no-such-model"})

    events = await harness.send("Где заказ ORD-1001?")

    assert [event.type for event in events][-3:] == ["error", "message", "done"]
    assert harness.llm.calls == []
    (row,) = await harness.stats()
    assert row["outcome"] == "fallback"
