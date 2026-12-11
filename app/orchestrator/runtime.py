"""Runtime: everything a node may touch. The application builds one at startup, tests from fakes."""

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

#: How long an operator has to decide on an irreversible action.
APPROVAL_TTL = timedelta(hours=24)
ROLES = frozenset(get_args(ModelRole))
#: What tells two variants apart for the agents: its models and its prompt versions.
VariantKey = tuple[tuple[tuple[str, str], ...], tuple[tuple[str, int], ...]]
#: Hears of every customer turn that ran to its end, with what went into it. The rollout
#: module listens, to run the turn again behind the scenes; nothing else does.
AfterTurn = Callable[[TurnDone], Awaitable[None]]

log = structlog.get_logger(__name__)


class ReleaseError(ValueError):
    """The variant names a role, a model or a prompt version that is not there."""


@dataclass(frozen=True, slots=True)
class Agents:
    """The three agents as one variant fixes them: behind its models, at its prompt versions."""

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
    #: Spans and counters. Tests leave it off; the application wires the real one.
    obs: Observability = field(default_factory=lambda: OFF)
    #: What a variant may call a model by. Empty means: as the settings name them.
    aliases: Mapping[str, ModelSpec] = field(default_factory=dict)
    after_turn: AfterTurn | None = None

    def __post_init__(self) -> None:
        if not self.aliases:
            self.aliases = model_aliases(self.settings)
        self._default = Agents.behind(self.llm, self.prompts)
        self._by_variant: dict[VariantKey, Agents] = {}

    async def report(self, done: TurnDone) -> None:
        """Tell whoever listens of a finished turn. A turn must survive a listener that cannot."""
        if self.after_turn is None:
            return
        try:
            await self.after_turn(done)
        except Exception:
            log.exception("turn.report_failed", conversation_id=done.input.session.conversation_id)

    def agents(self, release: Release) -> Agents:
        """The agents as the variant of this turn fixes them.

        Its models sit behind the roles it names and its versions of the prompts it names. A
        variant that names nothing gets the agents of every conversation, which are built once.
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
        """The models of the variant, by role. What is missing is said here, before a turn."""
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
