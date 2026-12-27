"""Ход на варианте: выполнились именно те модели и версии промптов, которые он называет."""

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
    # Модель варианта за роутером: большая, тогда как каждый обычный диалог использует малую.
    assert row["models"] == {"used": [settings.model_large]}
    assert row["prompts"] == {"used": ["router.classify@1"]}
    assert [(call.role, call.model) for call in harness.llm.calls] == [
        ("router", settings.model_large)
    ]
    assert harness.llm.model_for("router") == ModelSpec("fake", "fake-router")


async def test_a_variant_naming_what_is_not_there_fails_the_turn_and_says_so(
    harness: Harness,
) -> None:
    """Отказ до того, как спросят хоть одну модель: диалог получает fallback, а не полусырой ход."""
    routes(harness.llm, "order_status")
    harness.release = Release(variant="broken", models={"router": "no-such-model"})

    events = await harness.send("Где заказ ORD-1001?")

    assert [event.type for event in events][-3:] == ["error", "message", "done"]
    assert harness.llm.calls == []
    (row,) = await harness.stats()
    assert row["outcome"] == "fallback"
