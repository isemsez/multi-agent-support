"""A running orchestrator: in-memory checkpoints, mock services, the fake model, real storage."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver

from app.config import Settings
from app.integrations.resilience import Resilience
from app.integrations.tools import SupportTools
from app.llm.fake import FakeLlm
from app.orchestrator import texts
from app.orchestrator.checkpoint import checkpoint_serializer
from app.orchestrator.events import Event
from app.orchestrator.runner import Orchestrator
from app.orchestrator.runtime import Runtime
from app.orchestrator.state import Release
from app.prompts import PromptRegistry
from app.rag.embeddings import FakeEmbedder
from app.rag.ingest import ingest_directory
from app.state.db import Database
from app.state.models import Conversation
from app.state.repositories import Store
from mocks.common import ChaosRegistry
from tests.helpers import ANYA, MockApps, ServiceRouter, no_sleep

KNOWLEDGE_DIR = Path(__file__).resolve().parents[3] / "data" / "knowledge"
START = datetime(2026, 6, 1, 12, tzinfo=UTC)
REFUND_REASON = "не подошёл размер"


def routes(fake: FakeLlm, *intents: str) -> None:
    """Script the router: these intents in order, the last one repeating."""
    for intent in intents[:-1]:
        fake.decides("router", {"intent": intent, "confidence": 0.95}, times=1)
    fake.decides("router", {"intent": intents[-1], "confidence": 0.95})


def saying(text: str) -> Callable[[str], bool]:
    """Match the message of this turn. A prompt carries the history too; the new text ends it."""
    return lambda prompt: prompt.rstrip().endswith(text)


def of_type(events: Sequence[Event], kind: str) -> list[Event]:
    return [event for event in events if event.type == kind]


def message_of(events: Sequence[Event]) -> str:
    messages = of_type(events, "message")
    assert messages, f"no message in {[event.type for event in events]}"
    return str(messages[-1].data["text"])


def question_of(events: Sequence[Event]) -> dict[str, Any] | None:
    questions = of_type(events, "question")
    return dict(questions[-1].data) if questions else None


def ticket_of(events: Sequence[Event]) -> dict[str, Any]:
    """The `escalation` event: the ticket number and the reason."""
    escalations = of_type(events, "escalation")
    assert escalations, f"no escalation in {[event.type for event in events]}"
    return dict(escalations[-1].data)


def done_of(events: Sequence[Event]) -> dict[str, Any]:
    done = of_type(events, "done")
    assert done, f"no done in {[event.type for event in events]}"
    return dict(done[-1].data)


def tools_of(events: Sequence[Event]) -> list[str]:
    return [str(event.data["name"]) for event in of_type(events, "tool")]


def steps_of(events: Sequence[Event]) -> list[str]:
    ended = (event for event in of_type(events, "step") if event.data["phase"] == "end")
    return [str(event.data["name"]) for event in ended]


@dataclass
class Harness:
    db: Database
    store: Store
    llm: FakeLlm
    tools: SupportTools
    orders_chaos: ChaosRegistry
    refunds_chaos: ChaosRegistry
    runtime: Runtime
    orchestrator: Orchestrator
    conversation: Conversation
    release: Release
    #: The mock services the tools of the harness talk to, in process.
    orders: FastAPI
    refunds: FastAPI
    clock: list[datetime] = field(default_factory=lambda: [START])
    turns: list[list[Event]] = field(default_factory=list)

    def restart(self, checkpointer: Any) -> None:
        """The process starts again: a new graph and checkpointer over the same stores."""
        self.orchestrator = Orchestrator(self.runtime, checkpointer)

    async def send(self, text: str) -> list[Event]:
        conversation = await self.saved()
        events = [
            event async for event in self.orchestrator.run(conversation, text, release=self.release)
        ]
        self.turns.append(events)
        self.clock[0] += timedelta(seconds=1)
        return events

    async def decide(
        self, approval_id: str, decision: str, *, note: str | None = None
    ) -> list[Event]:
        """An operator decides a pending approval: the record first, then the graph."""
        operator = "operator_olga"
        await self.store.decide_approval(UUID(approval_id), decision, by=operator, note=note)  # type: ignore[arg-type]
        conversation = await self.saved()
        events = [
            event
            async for event in self.orchestrator.decide(
                conversation,
                UUID(approval_id),
                decision,  # type: ignore[arg-type]
                by=operator,
                note=note,
                release=self.release,
            )
        ]
        self.turns.append(events)
        self.clock[0] += timedelta(seconds=1)
        return events

    async def saved(self) -> Conversation:
        saved = await self.store.conversation(self.conversation.id)
        assert saved is not None
        return saved

    async def stats(self) -> list[dict[str, Any]]:
        from sqlalchemy import select

        from app.state.models import TurnStat

        async with self.db.session() as session:
            rows = (await session.scalars(select(TurnStat).order_by(TurnStat.turn_no))).all()
            return [
                {
                    "turn": row.turn_no,
                    "variant": row.variant,
                    "intent": row.intent,
                    "outcome": row.outcome,
                    "reason": row.escalation_reason,
                    "llm_calls": row.llm_calls,
                    "tool_errors": row.tool_errors,
                    "prompts": row.prompts,
                    "models": row.models,
                }
                for row in rows
            ]

    async def outcomes(self) -> list[tuple[int, str]]:
        return [(row["turn"], str(row["outcome"])) for row in await self.stats()]

    async def history(self) -> list[tuple[str, str, str | None]]:
        from sqlalchemy import select

        from app.state.models import Message

        async with self.db.session() as session:
            ordered = select(Message).order_by(Message.created_at, Message.turn_no)
            rows = (await session.scalars(ordered)).all()
            return [(row.role, row.content, row.kind) for row in rows]

    async def trail(self) -> list[str]:
        return [entry.event_type for entry in await self.store.audit_trail(self.conversation.id)]

    async def refund_allowed(self, order_id: str = "ORD-1001") -> bool:
        eligibility = await self.tools.check_eligibility(order_id, customer_id=ANYA)
        return eligibility.eligible


async def ask_refund(harness: Harness, text: str) -> list[Event]:
    """One turn that names the order and the reason: the model supplies the reason."""
    routes(harness.llm, "refund", "other")
    harness.llm.decides("slot", {"reason": REFUND_REASON})
    return await harness.send(text)


@pytest.fixture
async def harness(db: Database, mock_apps: MockApps) -> AsyncIterator[Harness]:
    async with db.session() as session:
        await ingest_directory(session, KNOWLEDGE_DIR, FakeEmbedder())
    orders_chaos, refunds_chaos = ChaosRegistry(), ChaosRegistry()
    orders = mock_apps.orders(chaos=orders_chaos)
    refunds = mock_apps.refunds(orders_app=orders, chaos=refunds_chaos)
    tools = SupportTools(
        "http://localhost:8001",
        "http://localhost:8002",
        transport=ServiceRouter(orders, refunds, []),
        resilience=Resilience(sleep=no_sleep),
    )
    clock = [START]
    store = Store(db)
    llm = FakeLlm()
    runtime = Runtime(
        settings=Settings(_env_file=None, environment="test"),
        llm=llm,
        tools=tools,
        embedder=FakeEmbedder(),
        db=db,
        store=store,
        prompts=PromptRegistry(),
        now=lambda: clock[0],
    )
    orchestrator = Orchestrator(runtime, InMemorySaver(serde=checkpoint_serializer()))
    conversation = await store.create_conversation(user_id=ANYA)
    yield Harness(
        db=db,
        store=store,
        llm=llm,
        tools=tools,
        orders_chaos=orders_chaos,
        refunds_chaos=refunds_chaos,
        runtime=runtime,
        orchestrator=orchestrator,
        conversation=conversation,
        release=Release(),
        orders=orders,
        refunds=refunds,
        clock=clock,
    )
    await tools.close()


@pytest.fixture
async def refund_waiting_for_confirmation(harness: Harness) -> Harness:
    """A dialogue paused at the confirmation of a full refund of ORD-1001."""
    routes(harness.llm, "refund", "other")
    harness.llm.decides("slot", {"reason": None}, when=saying("из заказа ORD-1001"))
    harness.llm.decides("slot", {"reason": REFUND_REASON}, when=saying(REFUND_REASON.capitalize()))
    first = await harness.send("Хочу вернуть товар из заказа ORD-1001")
    assert message_of(first) == texts.SLOT_QUESTIONS["reason"]
    events = await harness.send("Не подошёл размер")
    assert question_of(events)["kind"] == "confirmation"  # type: ignore[index]
    return harness


@pytest.fixture
async def cancel_waiting_for_confirmation(harness: Harness) -> Harness:
    """Paused at the confirmation of cancelling ORD-1003, an order still in processing."""
    routes(harness.llm, "cancel", "other")
    events = await harness.send("Отмените заказ ORD-1003")
    assert question_of(events)["kind"] == "confirmation"  # type: ignore[index]
    return harness


@pytest.fixture
async def refund_awaiting_operator(harness: Harness) -> Harness:
    """A variant with operator approval: the customer confirmed, the operator has not decided."""
    harness.release = Release(human_approval_required=True)
    await ask_refund(harness, f"Вернуть товар из заказа ORD-1001, {REFUND_REASON}")
    events = await harness.send("Да")
    question = question_of(events)
    assert question is not None and question["kind"] == "human_approval"
    assert question["approval_id"]
    return harness


def advance(harness: Harness, **elapsed: Any) -> None:
    harness.clock[0] = harness.clock[0] + timedelta(**elapsed)
