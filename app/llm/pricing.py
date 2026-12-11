"""Token prices per model, in USD per million tokens."""

from __future__ import annotations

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
    def __init__(self, models: Mapping[str, ModelPrice], default: ModelPrice) -> None:
        self._models = dict(models)
        # A model missing from the catalog is priced as the most expensive known one.
        self._default = default

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> Pricing:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        models = {name: ModelPrice(**price) for name, price in raw["models"].items()}
        return cls(models, ModelPrice(**raw["default"]))

    def knows(self, model: str) -> bool:
        """Whether the catalog names the model; what it does not name is priced as the default."""
        return model in self._models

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
