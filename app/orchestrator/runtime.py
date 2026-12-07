"""Runtime: everything a node may touch. The application builds one at startup, tests from fakes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from app.agents.action import ActionAgent
from app.agents.knowledge import KnowledgeAgent
from app.agents.router import RouterAgent
from app.config import Settings
from app.integrations.tools import SupportTools, utc_now
from app.llm.types import LlmClient
from app.observability import Observability
from app.observability.observer import OFF
from app.prompts import PromptRegistry
from app.rag.embeddings import Embedder
from app.state.db import Database
from app.state.repositories import Store

#: How long an operator has to decide on an irreversible action.
APPROVAL_TTL = timedelta(hours=24)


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

    def __post_init__(self) -> None:
        self.router = RouterAgent(self.llm, self.prompts)
        self.knowledge = KnowledgeAgent(self.llm, self.prompts)
        self.action = ActionAgent(self.llm, self.prompts)
