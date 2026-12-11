"""Release variants: config/variants.yaml, read once and checked against what exists."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from app.llm.types import ModelAlias, ModelRole
from app.orchestrator.runtime import ReleaseError, Runtime
from app.orchestrator.state import QaMode, Release

VARIANTS_PATH = Path(__file__).resolve().parents[2] / "config" / "variants.yaml"
#: Always there: where a dialogue of a rolled-back variant goes.
STABLE = "stable"


class VariantsError(Exception):
    """The file of variants cannot be used as it is."""


class Variant(BaseModel):
    """What a variant fixes for a conversation. The fields are those of the release."""

    prompts: dict[str, int] = Field(default_factory=dict)
    models: dict[ModelRole, ModelAlias] = Field(default_factory=dict)
    rag_mode: Literal["hybrid", "vector"] = "hybrid"
    min_relevance: float = Field(default=0.55, ge=0, le=1)
    qa_mode: QaMode = "strict"
    human_approval_required: bool = False


class Variants:
    def __init__(self, variants: Mapping[str, Variant]) -> None:
        self._variants = dict(variants)

    @classmethod
    def load(cls, path: Path = VARIANTS_PATH) -> Variants:
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        body = raw.get("variants")
        if not isinstance(body, dict) or not body:
            raise VariantsError(f"{path}: a `variants` mapping is required")
        try:
            variants = {
                name: Variant.model_validate(definition) for name, definition in body.items()
            }
        except ValidationError as error:
            raise VariantsError(f"{path}: {error}") from error
        if STABLE not in variants:
            raise VariantsError(f"{path}: a `{STABLE}` variant is required")
        return cls(variants)

    def names(self) -> list[str]:
        return sorted(self._variants)

    def get(self, name: str) -> Variant | None:
        return self._variants.get(name)

    def release(self, name: str, *, prompts: Mapping[str, int] | None = None) -> Release:
        """The release a conversation runs on under this variant.

        `prompts` pins versions of its own: the active ones of the stable variant, which a
        rollback of the prompts moves.
        """
        variant = self._variants.get(name)
        if variant is None:
            raise ReleaseError(f"no variant {name!r} in {VARIANTS_PATH.name}")
        fields = variant.model_dump()
        fields["prompts"] = {**variant.prompts, **(prompts or {})}
        return Release(variant=name, **fields)

    def check(self, runtime: Runtime) -> None:
        """Every variant must be able to run a turn. The runtime builds its agents and names
        what is missing; better now than in the first dialogue that gets the variant."""
        for name in self.names():
            runtime.agents(self.release(name))
