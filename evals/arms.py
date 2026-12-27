"""Руки эксперимента: что меняет каждая рука и ради какой гипотезы она существует.

Рука — это релиз: тот же граф и те же сервисы, но с одним изменением. Базовые руки — `stable`
и `candidate` — это варианты из `config/variants.yaml` в том виде, как они определены там.
Каждая прочая рука — это `stable` с одним отличием, и именно это придаёт сравнению смысл.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import get_args

from app.config import Settings
from app.llm.types import ModelRole
from app.orchestrator.state import CLOSED_BOOK, Release
from app.rollout.variants import Variants

#: Порядок гипотез: H1, H2, H3.
HYPOTHESES: dict[str, str] = {
    "H1": "RAG against no RAG: grounding and hallucinations against latency",
    "H2": "The small model for the router against the large: cost against intent accuracy",
    "H3": "Hybrid retrieval against vectors only: the quality of the answers",
}


@dataclass(frozen=True, slots=True)
class Arm:
    name: str
    release: Release
    #: Гипотеза, на которую отвечает рука; `None` для базовой.
    hypothesis: str | None
    what: str


def arms(settings: Settings) -> dict[str, Arm]:
    """Все руки, какие есть, по имени."""
    variants = Variants.load()
    stable = variants.release("stable")
    candidate = variants.release("candidate")

    def moved(name: str, hypothesis: str | None, what: str, **changes: object) -> Arm:
        return Arm(name, stable.model_copy(update={"variant": name, **changes}), hypothesis, what)

    every_role_large = dict.fromkeys(get_args(ModelRole), "large")
    built = {
        "stable": Arm("stable", stable, None, "the stable variant as it is served"),
        "candidate": Arm(
            "candidate",
            candidate,
            None,
            "the release candidate: an operator's approval, a stricter bar for relevance,"
            " the answer of version 2",
        ),
        "no-rag": moved(
            "no-rag", "H1", "no knowledge base: the model answers from itself", rag_mode=CLOSED_BOOK
        ),
        "router-large": moved(
            "router-large",
            "H2",
            "the large model classifies",
            models={"router": "large"},
        ),
        "large-always": moved(
            "large-always",
            "H2",
            "the large model behind every role: the cost of never choosing a smaller one",
            models=every_role_large,
        ),
        "vector": moved(
            "vector", "H3", "vectors only, without the full-text search", rag_mode="vector"
        ),
    }
    # Локальная модель участвует только там, где она указана.
    if settings.local_small_model:
        built["router-local"] = moved(
            "router-local", "H2", "the local model classifies", models={"router": "local"}
        )
    return built


def arms_of(hypothesis: str, settings: Settings) -> list[Arm]:
    """Руки, которые отвечают на одну гипотезу: её собственные и `stable` для сравнения с ними."""
    every = arms(settings)
    return [
        every["stable"],
        *(arm for arm in every.values() if arm.hypothesis == hypothesis),
    ]
