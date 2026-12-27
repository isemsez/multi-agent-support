"""Варианты релиза: config/variants.yaml, читается один раз и сверяется с тем, что существует."""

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
#: Есть всегда: куда уходит диалог варианта после отката.
STABLE = "stable"


class VariantsError(Exception):
    """Файл вариантов нельзя использовать в том виде, как он есть."""


class Variant(BaseModel):
    """Что вариант закрепляет за диалогом. Поля — те же, что у релиза."""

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
        """Релиз, на котором диалог работает под этим вариантом.

        `prompts` закрепляет свои собственные версии: активные
        версии стабильного варианта, которые двигает откат промптов.
        """
        variant = self._variants.get(name)
        if variant is None:
            raise ReleaseError(f"no variant {name!r} in {VARIANTS_PATH.name}")
        fields = variant.model_dump()
        fields["prompts"] = {**variant.prompts, **(prompts or {})}
        return Release(variant=name, **fields)

    def check(self, runtime: Runtime) -> None:
        """Каждый вариант должен уметь провести ход. Runtime собирает его агентов и называет
        недостающее; лучше узнать сейчас, чем в первом диалоге, получившем этот вариант."""
        for name in self.names():
            runtime.agents(self.release(name))
