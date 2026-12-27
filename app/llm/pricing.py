"""Цены токенов по моделям, в долларах за миллион токенов."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.llm.types import Usage

#: Цены лежат вне пакета, чтобы смена цены была правкой одной строки, а не релизом.
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "pricing.yaml"
#: Модели, которые обслуживает сам проект, не стоят ничего за токен.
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
        # Модель, которой нет в каталоге, оценивается как самая дорогая из известных.
        self._default = default
        # Курс, по которому читали каталог: роутер списывает в рублях, и люди читают рубли.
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
        """Есть ли модель в каталоге; неназванная оценивается по умолчанию."""
        return model in self._models

    def to_rubles(self, usd: float) -> float:
        """Стоимость в долларах в виде рублей: курс тот же, по которому
        читали цены, поэтому цифра возвращается такой, какую списывает роутер."""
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
    """Рублей за доллар или отказ при запуске: любой курс, кроме положительного
    числа, сделал бы неверной каждую сумму в рублях, и притом незаметно."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"roubles for a dollar must be a number, not {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"roubles for a dollar must be positive and finite, not {value!r}")
    return float(value)
