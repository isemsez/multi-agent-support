"""Server-sent events, and a turn that runs to its end whatever the connection does."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

import structlog

from app.orchestrator import texts
from app.orchestrator.events import Event

log = structlog.get_logger(__name__)

#: With nothing to send for this long, the wire gets a comment so proxies keep the line open.
HEARTBEAT_SECONDS = 15.0


def _jsonable(value: Any) -> Any:
    if isinstance(value, UUID | datetime | date | Decimal):
        return str(value)
    raise TypeError(f"cannot be sent as JSON: {type(value).__name__}")


def sse(event: str, data: Any) -> str:
    """One event as the wire carries it."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=_jsonable)}\n\n"


def wire_event(event: Event) -> Iterator[str]:
    """One event as the client reads it: each source of a message gets an event of its own first."""
    if event.type == "message":
        for citation in event.data.get("citations", []):
            yield sse("citation", citation)
    yield sse(event.type, event.data)


class TurnStream:
    """Pumps a turn in a task of its own and queues the events for one reader.

    The reader may go away, as a browser does when its connection drops. The turn is not the
    reader's: it runs to the end, so the state and the history are left whole.
    """

    def __init__(self, events: AsyncIterator[Event]) -> None:
        self._events = events
        self._queue: asyncio.Queue[Event | None] = asyncio.Queue()
        self._reading = True
        self.finished = False
        self.task = asyncio.create_task(self._pump())

    async def _pump(self) -> None:
        try:
            async for event in self._events:
                if self._reading:
                    self._queue.put_nowait(event)
        except Exception:
            # Something threw outside the graph. It is logged, and the reader is told plainly.
            log.exception("turn.failed", reader_present=self._reading)
            if self._reading:
                self._queue.put_nowait(
                    Event("error", {"code": "turn_failed", "message": texts.TURN_FAILED})
                )
        finally:
            self.finished = True
            if self._reading:
                self._queue.put_nowait(None)

    def detach(self) -> None:
        """The reader is gone. The turn goes on; its events are dropped."""
        self._reading = False
        while not self._queue.empty():
            self._queue.get_nowait()

    async def read(self) -> AsyncIterator[Event | None]:
        """The events in order; `None` when nothing came for a while; ends after the last one."""
        while True:
            try:
                item = await asyncio.wait_for(self._queue.get(), HEARTBEAT_SECONDS)
            except TimeoutError:
                yield None
                continue
            if item is None:
                return
            yield item
