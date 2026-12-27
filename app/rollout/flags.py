"""Флаги релиза: строки в Postgres, чтение через короткий
кэш, изменения вступают в силу сразу и записываются в журнал.

Три флага, каждый — JSON-документ под своим ключом:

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
    #: Когда долю в последний раз подняли — на этом или на другом варианте.
    #: Canary считает ходы кандидата с этого момента, а не с прежней попытки.
    raised_at: datetime | None = None


class Shadow(BaseModel):
    enabled: bool = False
    variant: str = Field(default="candidate", min_length=1, max_length=64)


class PromptVersions(RootModel[dict[str, int | None]]):
    """Идентификатор промпта и версия, на которой он работает;
    `None` снимает закрепление, и тогда он работает на последней."""

    root: dict[str, int | None] = Field(default_factory=dict)


#: Каждый флаг и модель его значения. Значение модели по
#: умолчанию — то, что флаг держит, пока никто его не установил.
SCHEMAS: dict[str, type[BaseModel]] = {
    CANDIDATE: Candidate,
    SHADOW: Shadow,
    PROMPTS: PromptVersions,
}


class FlagError(ValueError):
    """Такого флага нет, либо значение не из тех, что он может держать."""


@dataclass(frozen=True, slots=True)
class Flags:
    """Все флаги разом."""

    candidate: Candidate
    shadow: Shadow
    prompts: dict[str, int] = field(default_factory=dict)

    @property
    def candidate_live(self) -> bool:
        """В работе: новые диалоги получают кандидата, а те, кто на нём, остаются на нём."""
        return self.candidate.traffic_pct > 0 and self.candidate.variant != "stable"

    def changed(self, key: str, value: Mapping[str, Any]) -> Flags:
        """Эти флаги такими, какими они будут после установки `key` в `value`."""
        if key == CANDIDATE:
            return self.__class__(Candidate.model_validate(value), self.shadow, self.prompts)
        if key == SHADOW:
            return self.__class__(self.candidate, Shadow.model_validate(value), self.prompts)
        return self.__class__(self.candidate, self.shadow, dict(value))


class ReleaseFlags:
    """Чтения идут через кэш на несколько секунд. Изменение сбрасывает кэш, поэтому
    новое значение сразу действует во всех процессах, читающих тот же Redis."""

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
        """Флаг, у которого заполнено всё, что он держит по умолчанию."""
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
        """Флаг в том виде, в каком он будет сохранён:
        присланное поверх того, что флаг держит сейчас.

        Поле, которого не было в запросе, сохраняет своё значение, поэтому новый
        вариант можно назвать, не сбросив его долю в ноль. Для кандидата момент подъёма
        выводится из долей до и после; для промптов `null` снимает закрепление версии.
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
        """Сохранить флаг, записать его строку в журнал и сбросить кэшированное значение."""
        await Store(self._db).set_flag(key, dict(value), by=by, kind=kind, event=dict(event or {}))
        if self._cache is not None:
            await self._cache.invalidate(key)


def _held(current: Flags, key: str) -> dict[str, Any]:
    """Что флаг держит сейчас."""
    if key == CANDIDATE:
        return current.candidate.model_dump(mode="json")
    if key == SHADOW:
        return current.shadow.model_dump(mode="json")
    return dict(current.prompts)


def _raised_at(before: Candidate, after: Mapping[str, Any], now: datetime) -> str | None:
    """Доля, поднятая с нуля или переведённая на другой вариант, начинает отсчёт с этого момента."""
    if after["traffic_pct"] == 0:
        return None
    if before.traffic_pct == 0 or before.variant != after["variant"]:
        return now.isoformat()
    return before.raised_at.isoformat() if before.raised_at is not None else None


def _said(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors()
    )
