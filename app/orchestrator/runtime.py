"""Runtime: всё, к чему может прикоснуться узел. Приложение
собирает его при запуске, тесты — из подставных моделей."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import cast, get_args

import structlog

from app.agents.action import ActionAgent
from app.agents.knowledge import KnowledgeAgent
from app.agents.router import RouterAgent
from app.config import Settings
from app.integrations.tools import SupportTools, utc_now
from app.llm.types import LlmClient, ModelRole, ModelSpec, model_aliases
from app.observability import Observability
from app.observability.observer import OFF
from app.orchestrator.state import Release, TurnDone
from app.prompts import PromptRegistry
from app.rag.embeddings import Embedder
from app.state.db import Database
from app.state.repositories import Store

#: Сколько времени у оператора есть, чтобы решить судьбу необратимого действия.
APPROVAL_TTL = timedelta(hours=24)
ROLES = frozenset(get_args(ModelRole))
#: Что отличает для агентов один вариант от другого: его модели и его версии промптов.
VariantKey = tuple[tuple[tuple[str, str], ...], tuple[tuple[str, int], ...]]
#: Узнаёт о каждом ходе клиента, дошедшем до конца, и о том, что в него вошло.
#: Слушает только модуль внедрения, чтобы провести ход заново в тени; больше никто.
AfterTurn = Callable[[TurnDone], Awaitable[None]]

log = structlog.get_logger(__name__)


class ReleaseError(ValueError):
    """Вариант называет роль, модель или версию промпта, которых нет."""


@dataclass(frozen=True, slots=True)
class Agents:
    """Три агента так, как их закрепляет вариант: его модели, его версии промптов."""

    router: RouterAgent
    knowledge: KnowledgeAgent
    action: ActionAgent

    @classmethod
    def behind(cls, llm: LlmClient, prompts: PromptRegistry) -> Agents:
        return cls(
            RouterAgent(llm, prompts), KnowledgeAgent(llm, prompts), ActionAgent(llm, prompts)
        )


@dataclass
class Runtime:
    settings: Settings
    llm: LlmClient
    tools: SupportTools
    embedder: Embedder
    db: Database
    store: Store
    prompts: PromptRegistry
    now: Callable[[], datetime] = utc_now
    approval_ttl: timedelta = APPROVAL_TTL
    #: Спаны и счётчики. Тесты оставляют его выключенным; приложение подключает настоящий.
    obs: Observability = field(default_factory=lambda: OFF)
    #: Как вариант может называть модель. Пусто значит: как их называют настройки.
    aliases: Mapping[str, ModelSpec] = field(default_factory=dict)
    after_turn: AfterTurn | None = None

    def __post_init__(self) -> None:
        if not self.aliases:
            self.aliases = model_aliases(self.settings)
        self._default = Agents.behind(self.llm, self.prompts)
        self._by_variant: dict[VariantKey, Agents] = {}

    async def report(self, done: TurnDone) -> None:
        """Сообщить слушающим о завершённом ходе. Ход должен
        пережить и слушателя, у которого не получилось."""
        if self.after_turn is None:
            return
        try:
            await self.after_turn(done)
        except Exception:
            log.exception("turn.report_failed", conversation_id=done.input.session.conversation_id)

    def agents(self, release: Release) -> Agents:
        """Агенты так, как их задаёт вариант этого хода.

        Его модели стоят за ролями, которые он называет, а его версии промптов —
        за промптами, которые он называет. Вариант, который ничего не называет,
        получает агентов, общих для всех диалогов; они собраны один раз.
        """
        if not release.models and not release.prompts:
            return self._default
        key: VariantKey = (
            tuple(sorted(release.models.items())),
            tuple(sorted(release.prompts.items())),
        )
        built = self._by_variant.get(key)
        if built is None:
            built = Agents.behind(
                self.llm.bound(self._models(release)), self.prompts.with_versions(release.prompts)
            )
            self._by_variant[key] = built
        return built

    def _models(self, release: Release) -> dict[ModelRole, ModelSpec]:
        """Модели варианта по ролям. О том, чего не хватает, говорится здесь, до хода."""
        unknown = [
            f"{prompt_id} v{version}"
            for prompt_id, version in release.prompts.items()
            if version not in self.prompts.versions(prompt_id)
        ]
        if unknown:
            raise ReleaseError(f"variant {release.variant!r} names no such prompt: {unknown}")
        models: dict[ModelRole, ModelSpec] = {}
        for role, name in release.models.items():
            if role not in ROLES:
                raise ReleaseError(f"variant {release.variant!r} names no such role: {role!r}")
            try:
                models[cast(ModelRole, role)] = self.aliases[name]
            except KeyError:
                known = ", ".join(sorted(self.aliases))
                raise ReleaseError(
                    f"variant {release.variant!r} calls a model {name!r};"
                    f" the settings name: {known}"
                ) from None
        return models
