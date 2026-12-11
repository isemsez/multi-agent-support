"""Persistence of the dialogue: conversations, turns, tickets, approvals, audit."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.orchestrator.state import HistoryMessage
from app.state.db import Database
from app.state.models import (
    Approval,
    AuditLog,
    Conversation,
    Message,
    RolloutEvent,
    ShadowQueueItem,
    Ticket,
    TurnStat,
)
from app.state.repositories import (
    NewMessage,
    NotFound,
    NotPending,
    Store,
    StoreError,
    TurnRecord,
    ticket_number,
    transcript,
)

pytestmark = pytest.mark.integration

HOUR_AGO = datetime.now(UTC) - timedelta(hours=1)


@pytest.fixture
async def store(db: Database) -> Store:
    return Store(db)


@pytest.fixture
async def conversation(store: Store) -> Conversation:
    return await store.create_conversation(user_id="cust_anya", client_ip="127.0.0.1")


def turn(conversation: Conversation, **changes) -> TurnRecord:
    fields: dict = {
        "conversation_id": conversation.id,
        "scenario_id": "sc-1",
        "turn_no": 1,
        "variant": "stable",
        "outcome": "answered",
        "latency_ms": 120,
        "messages": [NewMessage("user", "Где заказ?"), NewMessage("assistant", "В пути", "answer")],
        "cost_usd": Decimal("0.0012"),
        "tokens_in": 10,
        "tokens_out": 5,
        "llm_calls": 1,
        "models": ["deepseek-flash", "deepseek-flash"],
        "prompts": ["router.classify@1"],
        "ttfb_ms": 100,
        "now": HOUR_AGO,
    }
    fields.update(changes)
    return TurnRecord(**fields)


async def test_a_turn_is_recorded_with_its_messages_and_counters(store, conversation) -> None:
    await store.record_turn(turn(conversation))

    saved = await store.conversation(conversation.id)
    assert (saved.turn_count, saved.current_scenario_id, saved.unclear_count) == (1, "sc-1", 0)
    assert saved.cost_usd == Decimal("0.0012")
    assert saved.last_active_at == HOUR_AGO
    assert [(m.role, m.content) for m in await store.history(conversation.id)] == [
        ("user", "Где заказ?"),
        ("assistant", "В пути"),
    ]
    assert await store.cost_of_conversation(conversation.id) == Decimal("0.0012")
    assert await store.cost_since(HOUR_AGO - timedelta(minutes=1)) == Decimal("0.0012")
    assert await store.cost_since(datetime.now(UTC) + timedelta(days=1)) == Decimal(0)


async def test_costs_add_up_over_turns(db: Database, store, conversation) -> None:
    await store.record_turn(turn(conversation))
    await store.record_turn(
        turn(
            conversation, turn_no=2, cost_usd=Decimal("0.002"), messages=[NewMessage("user", "да")]
        )
    )

    saved = await store.conversation(conversation.id)
    assert saved.turn_count == 2
    assert saved.cost_usd == Decimal("0.0032")
    assert len(await store.history(conversation.id)) == 3
    async with db.session() as session:
        stats = (await session.scalars(select(TurnStat))).all()
        row = next(item for item in stats if item.turn_no == 2)
    assert len(stats) == 2
    assert (row.models, row.prompts) == (
        {"used": ["deepseek-flash"]},
        {"used": ["router.classify@1"]},
    )


async def test_a_closed_scenario_clears_the_pointer_and_the_status_follows(
    store, conversation
) -> None:
    await store.record_turn(
        turn(
            conversation, scenario_closed=True, conversation_status="escalated", outcome="escalated"
        )
    )

    saved = await store.conversation(conversation.id)
    assert (saved.current_scenario_id, saved.status) == (None, "escalated")

    await store.record_turn(
        turn(conversation, turn_no=2, conversation_status="active", scenario_id="sc-2")
    )
    saved = await store.conversation(conversation.id)
    assert (saved.current_scenario_id, saved.status) == ("sc-2", "active")


async def test_the_turn_counter_never_goes_back(store, conversation) -> None:
    await store.record_turn(turn(conversation, turn_no=7))

    await store.record_turn(turn(conversation, turn_no=3, messages=[]))

    assert (await store.conversation(conversation.id)).turn_count == 7


async def test_history_keeps_the_last_twenty_messages_oldest_first(store, conversation) -> None:
    for number in range(25):
        await store.record_turn(
            turn(
                conversation,
                turn_no=number,
                now=HOUR_AGO + timedelta(seconds=number),
                messages=[NewMessage("user", f"m{number}")],
            )
        )

    history = await store.history(conversation.id)

    assert [item.content for item in history] == [f"m{number}" for number in range(5, 25)]


async def test_a_turn_of_an_unknown_conversation_is_refused(store) -> None:
    with pytest.raises(NotFound):
        await store.record_turn(turn(Conversation(id=uuid4())))


async def test_a_ticket_takes_the_dialogue_over_and_gives_it_back(store, conversation) -> None:
    ticket = await store.create_ticket(
        conversation.id,
        scenario_id="sc-1",
        reason="USER_REQUESTED",
        summary={"problem": "хочет человека"},
        transcript="USER: Позовите оператора",
    )

    assert ticket.status == "open"
    assert ticket_number(ticket.id) == f"SR-{ticket.id.hex[:8].upper()}"
    assert (await store.conversation(conversation.id)).status == "escalated"
    assert (await store.open_ticket(conversation.id)).id == ticket.id
    assert [item.id for item in await store.tickets(status="open")] == [ticket.id]

    released = await store.release_ticket(ticket.id, by="operator-1")

    assert released.status == "released"
    assert (await store.conversation(conversation.id)).status == "active"
    assert await store.open_ticket(conversation.id) is None
    assert await store.tickets(status="open") == []
    with pytest.raises(StoreError):
        await store.release_ticket(ticket.id, by="operator-1")


async def test_an_approval_is_decided_once(store, conversation) -> None:
    approval = await store.create_approval(
        conversation.id,
        scenario_id="sc-1",
        thread_id=f"{conversation.id}:sc-1",
        action={"action": "create_refund", "order_id": "ORD-1001"},
        expires_at=datetime.now(UTC) + timedelta(hours=24),
    )
    assert [item.id for item in await store.pending_approvals()] == [approval.id]

    decided = await store.decide_approval(approval.id, "approved", by="operator-1")

    assert (decided.status, decided.decided_by) == ("approved", "operator-1")
    assert await store.pending_approvals() == []
    with pytest.raises(NotPending):
        await store.decide_approval(approval.id, "rejected", by="operator-2")
    with pytest.raises(NotFound):
        await store.decide_approval(uuid4(), "approved", by="operator-1")


async def test_comments_and_revocation_of_a_pending_approval(store, conversation, db) -> None:
    approval = await store.create_approval(
        conversation.id,
        scenario_id="sc-1",
        thread_id=f"{conversation.id}:sc-1",
        action={"action": "cancel_order"},
        expires_at=datetime.now(UTC) + timedelta(hours=24),
    )

    await store.add_approval_comment(approval.id, "Очень жду")
    await store.add_approval_comment(approval.id, "Ну что там?")
    assert await store.revoke_approval(approval.id, "клиент отказался") is True
    assert await store.revoke_approval(approval.id, "ещё раз") is False
    with pytest.raises(NotFound):
        await store.add_approval_comment(uuid4(), "потеряно")

    async with db.session() as session:
        saved = await session.get(Approval, approval.id)
    assert [item["text"] for item in saved.comments["items"]] == ["Очень жду", "Ну что там?"]
    assert (saved.status, saved.note) == ("revoked", "клиент отказался")


async def test_the_audit_trail_is_ordered_and_survives_the_scenario(store, conversation) -> None:
    await store.audit(
        "approval_requested",
        conversation_id=conversation.id,
        scenario_id="sc-1",
        payload={"action": "create_refund"},
    )
    await store.audit("action_executed", conversation_id=conversation.id, payload={"ok": True})

    trail = await store.audit_trail(conversation.id)

    assert [entry.event_type for entry in trail] == ["approval_requested", "action_executed"]
    assert trail[0].scenario_id == "sc-1"


async def test_what_is_appended_keeps_its_order_whatever_the_clock_says(
    db: Database, store, conversation
) -> None:
    """`created_at` is a clock's reading, and a clock can be stepped back — by seconds, in a
    virtual machine. The order of arrival is kept by a number that only grows."""
    async with db.session() as session:
        # Three turns come in line, and are written to the audit trail and the journal. The
        # clock says the first was the last to come.
        readings = (HOUR_AGO, HOUR_AGO - timedelta(minutes=1), HOUR_AGO - timedelta(minutes=2))
        for turn_no, said_the_clock in enumerate(readings, start=1):
            session.add(
                ShadowQueueItem(
                    conversation_id=conversation.id,
                    scenario_id="sc-1",
                    turn_no=turn_no,
                    input={},
                    created_at=said_the_clock,
                )
            )
            session.add(
                AuditLog(
                    conversation_id=conversation.id,
                    event_type=f"event_{turn_no}",
                    created_at=said_the_clock,
                )
            )
            session.add(RolloutEvent(kind=f"journal_{turn_no}", created_at=said_the_clock))
        await session.commit()

    taken = [await store.claim_shadow() for _ in range(3)]

    assert [item.turn_no for item in taken] == [1, 2, 3]
    for item in taken:
        await store.finish_shadow(item, status="done", candidate={}, diff={})
    assert [run["turn_no"] for run in await store.shadow_runs()] == [3, 2, 1]
    trail = await store.audit_trail(conversation.id)
    assert [entry.event_type for entry in trail] == ["event_1", "event_2", "event_3"]
    journal = await store.rollout_events()
    assert [event["kind"] for event in journal] == ["journal_3", "journal_2", "journal_1"]


async def test_set_scenario(db: Database, store, conversation) -> None:
    await store.set_scenario(conversation.id, "sc-9", status="escalated")

    assert (await store.conversation(conversation.id)).current_scenario_id == "sc-9"
    async with db.session() as session:
        assert await session.get(Conversation, conversation.id) is not None
        assert (await session.scalars(select(Message))).all() == []
        assert (await session.scalars(select(Ticket))).all() == []


def test_transcript_shows_the_spoken_tail() -> None:
    messages = [
        HistoryMessage(role="tool", content="tool output"),
        *(HistoryMessage(role="user", content=f"m{n}") for n in range(15)),
    ]

    assert transcript(messages, limit=3) == "USER: m12\nUSER: m13\nUSER: m14"
