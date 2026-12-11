"""The arms of an experiment: what each one changes, and the hypothesis it is there to answer.

An arm is a release: the same graph, the same services, with one thing moved. The baselines —
`stable` and `candidate` — are the variants of `config/variants.yaml` as they are defined there;
every other arm is `stable` with one difference, which is what makes a comparison mean anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import get_args

from app.config import Settings
from app.llm.types import ModelRole
from app.orchestrator.state import CLOSED_BOOK, Release
from app.rollout.variants import Variants

#: The order the hypotheses come in, as the brief numbers them.
HYPOTHESES: dict[str, str] = {
    "H1": "RAG against no RAG: grounding and hallucinations against latency",
    "H2": "The small model for the router against the large: cost against intent accuracy",
    "H3": "Hybrid retrieval against vectors only: the quality of the answers",
}


@dataclass(frozen=True, slots=True)
class Arm:
    name: str
    release: Release
    #: The hypothesis the arm answers; `None` for a baseline.
    hypothesis: str | None
    what: str


def arms(settings: Settings) -> dict[str, Arm]:
    """Every arm there is, by name."""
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
    # The local model takes part only where one is named.
    if settings.local_small_model:
        built["router-local"] = moved(
            "router-local", "H2", "the local model classifies", models={"router": "local"}
        )
    return built


def arms_of(hypothesis: str, settings: Settings) -> list[Arm]:
    """The arms that answer one hypothesis: its own, and `stable` to compare them with."""
    every = arms(settings)
    return [
        every["stable"],
        *(arm for arm in every.values() if arm.hypothesis == hypothesis),
    ]
