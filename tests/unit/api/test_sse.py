"""The stream that keeps a turn running when its reader goes away, and the shape of an event."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from app.api import sse as sse_module
from app.api.sse import TurnStream, sse, wire_event
from app.orchestrator import texts
from app.orchestrator.events import Event


async def counted_turn(log: list[str]) -> AsyncIterator[Event]:
    for name in ("a", "b", "c"):
        await asyncio.sleep(0.01)
        log.append(f"sent {name}")
        yield Event("step", {"name": name})
    log.append("finished")


async def test_the_turn_runs_to_its_end_after_the_reader_leaves() -> None:
    log: list[str] = []
    stream = TurnStream(counted_turn(log))
    reader = stream.read()
    assert (await anext(reader)).data["name"] == "a"

    # The browser is gone after the first event. The turn is not.
    stream.detach()
    await stream.task

    assert log == ["sent a", "sent b", "sent c", "finished"]
    assert stream.finished


async def test_the_reader_gets_every_event_in_order_until_the_end() -> None:
    stream = TurnStream(counted_turn([]))

    events = [event async for event in stream.read()]

    assert [event.data["name"] for event in events] == ["a", "b", "c"]


async def test_a_quiet_turn_keeps_the_line_open(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sse_module, "HEARTBEAT_SECONDS", 0.02)

    async def quiet() -> AsyncIterator[Event]:
        await asyncio.sleep(0.07)
        yield Event("done", {})

    events = [event async for event in TurnStream(quiet()).read()]

    assert events[-1] == Event("done", {})
    assert events[0] is None  # nothing came for a while: the reader is told to hold the line
    await asyncio.sleep(0)


async def test_a_turn_that_throws_outside_the_graph_is_told_to_the_reader() -> None:
    async def broken() -> AsyncIterator[Event]:
        yield Event("step", {"name": "a"})
        raise RuntimeError("the database is gone")

    events = [event async for event in TurnStream(broken()).read()]

    assert [event.type for event in events] == ["step", "error"]
    assert events[1].data == {"code": "turn_failed", "message": texts.TURN_FAILED}


def test_an_event_is_written_as_the_wire_carries_it() -> None:
    assert sse("message", {"text": "Привет", "n": 1}) == (
        'event: message\ndata: {"text": "Привет", "n": 1}\n\n'
    )


def test_every_source_of_a_message_is_an_event_of_its_own() -> None:
    message = Event("message", {"text": "x", "citations": [{"index": 1}, {"index": 2}]})

    chunks = list(wire_event(message))

    assert [chunk.splitlines()[0] for chunk in chunks] == [
        "event: citation",
        "event: citation",
        "event: message",
    ]
