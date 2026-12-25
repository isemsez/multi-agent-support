"""The price table: cache split, unknown models, the catalogue in use, local models, roubles."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import pytest
import yaml

from app.config import Settings
from app.llm.pricing import DEFAULT_PATH, ModelPrice, Pricing
from app.llm.types import Usage

#: A table of one's own: the numbers of the catalogue move with the price list.
DEAR = ModelPrice(input_cache_hit=2.0, input_cache_miss=50.0, output=400.0)
TABLE = Pricing(
    {
        "cheap": ModelPrice(input_cache_hit=1.0, input_cache_miss=10.0, output=100.0),
        "dear": DEAR,
    },
    DEAR,
    rub_per_usd=80.0,
)


def test_input_is_split_by_cache_hit_and_miss() -> None:
    usage = Usage(prompt_tokens=1000, completion_tokens=100, cached_prompt_tokens=400)

    cost = TABLE.cost("cheap", usage)

    assert cost == pytest.approx((400 * 1.0 + 600 * 10.0 + 100 * 100.0) / 1_000_000)


def test_an_unknown_model_is_priced_as_the_dearest_known_one() -> None:
    usage = Usage(prompt_tokens=1000, completion_tokens=1000)

    assert TABLE.knows("brand-new-model") is False
    assert TABLE.cost("brand-new-model", usage) == TABLE.cost("dear", usage)


def test_models_served_locally_are_free() -> None:
    assert TABLE.cost("qwen3:4b", Usage(1000, 1000), provider="ollama") == 0.0


def test_a_cost_in_dollars_is_read_in_roubles_at_the_rate_of_the_table() -> None:
    """The router bills in roubles, and the table is its prices at one rate: a cost in dollars is
    the roubles it bills at that same rate, and at no rate of the day."""
    assert TABLE.to_rubles(0.0125) == pytest.approx(1.0)
    assert TABLE.to_rubles(0.0) == 0.0


def catalogue() -> dict[str, object]:
    raw: dict[str, object] = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))
    return raw


def test_the_catalogue_prices_the_models_in_use_and_says_whence_its_numbers() -> None:
    """Found on moving to another source of the models: a name the catalog does not know is
    priced as the dearest one, and the cheap model had cost as much as the strong."""
    settings = Settings(_env_file=None)
    pricing = Pricing.load()

    for name in (settings.model_small, settings.model_large):
        assert pricing.knows(name)
    usage = Usage(prompt_tokens=1000, completion_tokens=1000)
    assert pricing.cost(settings.model_small, usage) < pricing.cost(settings.model_large, usage)

    source = catalogue()["source"]
    assert isinstance(source, dict)
    assert source["router"] == settings.llm_base_url
    assert set(source) == {"router", "read_on", "rub_per_usd"}
    assert pricing.rub_per_usd == source["rub_per_usd"]


def test_the_default_price_is_never_below_a_model_of_the_catalogue() -> None:
    """An unknown model priced below a known one would understate what a turn costs."""
    raw = catalogue()
    models, default = raw["models"], raw["default"]
    assert isinstance(models, dict) and isinstance(default, dict)

    for price in models.values():
        for field, value in price.items():
            assert default[field] >= value, field


@pytest.mark.parametrize("rate", [0, -80, math.inf, math.nan, "80.77", None, True])
def test_a_rate_that_is_no_positive_number_is_refused(rate: object) -> None:
    """Nought or a negative rate would make every rouble figure wrong, and quietly; anything that
    is no number would fail on every turn instead of at start-up."""
    with pytest.raises(ValueError, match="roubles for a dollar"):
        Pricing({}, DEAR, rub_per_usd=cast(float, rate))


def test_a_catalogue_without_a_usable_rate_stops_the_start(tmp_path: Path) -> None:
    target = tmp_path / "pricing.yaml"
    target.write_text(
        yaml.safe_dump({"source": {"rub_per_usd": 0}, "models": {}, "default": {}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="roubles for a dollar"):
        Pricing.load(target)
