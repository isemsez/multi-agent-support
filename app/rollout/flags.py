"""Release flags: rows in Postgres, read through a short cache, changed at once and journaled.

Three flags, each a JSON document under its key:

  candidate   the variant being rolled out and its share of the traffic, in percent
  shadow      whether live turns are replayed on a variant behind the scenes
  prompts     the version the stable variant runs each prompt at
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field, RootModel, ValidationError

from app.state.db import Database
from app.state.redis import FlagCache
from app.state.repositories import Store

CANDIDATE = "candidate"
SHADOW = "shadow"
PROMPTS = "prompts"


class Candidate(BaseModel):
    variant: str = Field(default="candidate", min_length=1, max_length=64)
    traffic_pct: int = Field(default=0, ge=0, le=100)
    #: When the share was last raised, or raised for another variant. The canary counts the
    #: turns of the candidate from then, not those of an earlier attempt.
    raised_at: datetime | None = None


class Shadow(BaseModel):
    enabled: bool = False
    variant: str = Field(default="candidate", min_length=1, max_length=64)


class PromptVersions(RootModel[dict[str, int | None]]):
    """Prompt id and the version it runs at; `None` unpins it, and it runs at its latest."""

    root: dict[str, int | None] = Field(default_factory=dict)


#: Every flag, and the model of its value. What the model holds by default is what the flag
#: holds before anybody sets it.
SCHEMAS: dict[str, type[BaseModel]] = {
    CANDIDATE: Candidate,
    SHADOW: Shadow,
    PROMPTS: PromptVersions,
}


class FlagError(ValueError):
    """There is no such flag, or the value is not one it can hold."""


@dataclass(frozen=True, slots=True)
class Flags:
    """Every flag at once."""

    candidate: Candidate
    shadow: Shadow
    prompts: dict[str, int] = field(default_factory=dict)

    @property
    def candidate_live(self) -> bool:
        """In service: new dialogues get the candidate, and those on it stay on it."""
        return self.candidate.traffic_pct > 0 and self.candidate.variant != "stable"

    def changed(self, key: str, value: Mapping[str, Any]) -> Flags:
        """These flags as they would be after `key` was set to `value`."""
        if key == CANDIDATE:
            return self.__class__(Candidate.model_validate(value), self.shadow, self.prompts)
        if key == SHADOW:
            return self.__class__(self.candidate, Shadow.model_validate(value), self.prompts)
        return self.__class__(self.candidate, self.shadow, dict(value))


class ReleaseFlags:
    """Reads go through a cache of a few seconds; a change drops the cached value, so it holds
    at once for every process that reads the same Redis."""

    def __init__(
        self,
        db: Database,
        cache: FlagCache | None = None,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._db = db
        self._cache = cache
        self._now = now

    async def get(self, key: str) -> dict[str, Any]:
        """The flag with everything it holds by default filled in."""
        if key not in SCHEMAS:
            raise FlagError(f"no flag {key!r}; there are: {', '.join(SCHEMAS)}")
        cached = await self._cache.get(key) if self._cache is not None else None
        if cached is not None:
            return cached
        stored = await Store(self._db).flag(key)
        value = {**SCHEMAS[key]().model_dump(mode="json"), **(stored or {})}
        if self._cache is not None:
            await self._cache.set(key, value)
        return value

    async def all(self) -> Flags:
        return Flags(
            candidate=Candidate.model_validate(await self.get(CANDIDATE)),
            shadow=Shadow.model_validate(await self.get(SHADOW)),
            prompts=dict(await self.get(PROMPTS)),
        )

    def clean(self, key: str, value: Mapping[str, Any], *, current: Flags) -> dict[str, Any]:
        """The flag as it will be stored: what was sent, over what the flag holds now.

        A field not sent keeps its value, so a new variant can be named without its share
        falling back to zero. For the candidate, the moment of raising follows from the shares
        before and after; for the prompts, `null` unpins a version.
        """
        model = SCHEMAS.get(key)
        if model is None:
            raise FlagError(f"no flag {key!r}; there are: {', '.join(SCHEMAS)}")
        try:
            checked = model.model_validate({**_held(current, key), **value})
        except ValidationError as error:
            raise FlagError(f"{key}: {_said(error)}") from error
        clean = checked.model_dump(mode="json")
        if key == CANDIDATE:
            clean["raised_at"] = _raised_at(current.candidate, clean, self._now())
        if key == PROMPTS:
            clean = {prompt: version for prompt, version in clean.items() if version is not None}
        return clean

    async def set(
        self,
        key: str,
        value: Mapping[str, Any],
        *,
        by: str,
        kind: str = "flag_set",
        event: Mapping[str, Any] | None = None,
    ) -> None:
        """Store the flag, write its line in the journal and drop the cached value."""
        await Store(self._db).set_flag(key, dict(value), by=by, kind=kind, event=dict(event or {}))
        if self._cache is not None:
            await self._cache.invalidate(key)


def _held(current: Flags, key: str) -> dict[str, Any]:
    """What the flag holds now."""
    if key == CANDIDATE:
        return current.candidate.model_dump(mode="json")
    if key == SHADOW:
        return current.shadow.model_dump(mode="json")
    return dict(current.prompts)


def _raised_at(before: Candidate, after: Mapping[str, Any], now: datetime) -> str | None:
    """A share raised from zero, or raised for another variant, starts being counted now."""
    if after["traffic_pct"] == 0:
        return None
    if before.traffic_pct == 0 or before.variant != after["variant"]:
        return now.isoformat()
    return before.raised_at.isoformat() if before.raised_at is not None else None


def _said(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors()
    )
