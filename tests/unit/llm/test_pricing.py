"""The price table: cache split, unknown models, free local models."""

from __future__ import annotations

import pytest

from app.llm.pricing import Pricing
from app.llm.types import Usage


def test_input_is_split_by_cache_hit_and_miss() -> None:
    usage = Usage(prompt_tokens=1000, completion_tokens=100, cached_prompt_tokens=400)

    cost = Pricing.load().cost("deepseek-flash", usage)

    assert cost == pytest.approx((400 * 0.006 + 600 * 0.3 + 100 * 1.2) / 1_000_000)


def test_an_unknown_model_is_priced_as_the_most_expensive_known_one() -> None:
    pricing = Pricing.load()
    usage = Usage(prompt_tokens=1000, completion_tokens=1000)

    assert pricing.cost("brand-new-model", usage) == pricing.cost("deepseek-v4-pro", usage)


def test_models_served_locally_are_free() -> None:
    assert Pricing.load().cost("qwen3:4b", Usage(1000, 1000), provider="ollama") == 0.0
