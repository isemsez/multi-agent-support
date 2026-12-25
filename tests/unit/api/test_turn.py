"""What the interface reads at the end of a turn: its cost in roubles, whatever ran in the turn."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import cast

from app.api.service import Turn
from app.orchestrator.events import Event
from app.state.redis import ConversationLock


class Unlocked:
    """Stands in for the conversation lock: it says when it was released."""

    def __init__(self) -> None:
        self.released: list[str] = []

    async def release(self, key: str) -> None:
        self.released.append(key)


async def read(events: list[Event]) -> tuple[list[Event], Unlocked]:
    async def source() -> AsyncIterator[Event]:
        for event in events:
            yield event

    lock = Unlocked()
    turn = Turn(source(), cast(ConversationLock, lock), "id", rub_per_usd=80.0)
    return [event async for event in turn.events()], lock


async def test_the_end_of_a_turn_says_its_cost_in_roubles() -> None:
    events, lock = await read(
        [Event("step", {"name": "a"}), Event("done", {"cost_usd": 0.00125, "outcome": "answered"})]
    )

    assert events == [
        Event("step", {"name": "a"}),
        Event("done", {"cost_usd": 0.00125, "outcome": "answered", "cost_rub": 0.1}),
    ]
    assert lock.released == ["id"]


async def test_a_turn_that_ran_no_model_costs_nothing_in_roubles() -> None:
    """Found in review: two ends of a turn carry no dollars — a stale scenario, and a card number
    in a paused slot. Reading the missing figure as an error would fail a turn that went well."""
    events, lock = await read([Event("done", {"outcome": "declined"})])

    assert events == [Event("done", {"outcome": "declined", "cost_rub": 0.0})]
    assert lock.released == ["id"]
