"""Token prices per model, in USD per million tokens."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.llm.types import Usage

#: Prices live outside the package so a price change is a one-line edit, not a release.
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "pricing.yaml"
#: Models served by the project itself cost nothing per token.
FREE_PROVIDERS = frozenset({"ollama", "fake"})


@dataclass(frozen=True, slots=True)
class ModelPrice:
    input_cache_hit: float
    input_cache_miss: float
    output: float


class Pricing:
    def __init__(
        self, models: Mapping[str, ModelPrice], default: ModelPrice, *, rub_per_usd: float
    ) -> None:
        self._models = dict(models)
        # A model missing from the catalog is priced as the most expensive known one.
        self._default = default
        # The rate the catalog was read at: the router bills in roubles, and people read roubles.
        self._rub_per_usd = _rate(rub_per_usd)

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> Pricing:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        models = {name: ModelPrice(**price) for name, price in raw["models"].items()}
        rate = _rate(raw["source"]["rub_per_usd"])
        return cls(models, ModelPrice(**raw["default"]), rub_per_usd=rate)

    @property
    def rub_per_usd(self) -> float:
        return self._rub_per_usd

    def knows(self, model: str) -> bool:
        """Whether the catalog names the model; what it does not name is priced as the default."""
        return model in self._models

    def to_rubles(self, usd: float) -> float:
        """A cost in dollars as the roubles it is: the same rate the prices were read at, so a
        cost comes back as what the router bills."""
        return usd * self._rub_per_usd

    def cost(self, model: str, usage: Usage, *, provider: str = "deepseek") -> float:
        if provider in FREE_PROVIDERS:
            return 0.0
        price = self._models.get(model, self._default)
        total = (
            usage.cached_prompt_tokens * price.input_cache_hit
            + usage.cache_miss_tokens * price.input_cache_miss
            + usage.completion_tokens * price.output
        )
        return round(total / 1_000_000, 10)


def _rate(value: object) -> float:
    """Roubles for a dollar, or a refusal at start-up: a rate that is not a positive number
    would make every rouble figure wrong, and quietly so."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"roubles for a dollar must be a number, not {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"roubles for a dollar must be positive and finite, not {value!r}")
    return float(value)
