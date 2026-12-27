"""События сервера (SSE) и ход, который доводится до конца, что бы ни случилось с соединением."""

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

#: Если столько времени нечего отправить, в поток уходит
#: комментарий, чтобы прокси держали соединение открытым.
HEARTBEAT_SECONDS = 15.0


def _jsonable(value: Any) -> Any:
    if isinstance(value, UUID | datetime | date | Decimal):
        return str(value)
    raise TypeError(f"cannot be sent as JSON: {type(value).__name__}")


def sse(event: str, data: Any) -> str:
    """Одно событие в том виде, как оно идёт в сеть."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=_jsonable)}\n\n"


def wire_event(event: Event) -> Iterator[str]:
    """Одно событие в том виде, как его читает клиент: каждый
    источник сообщения сначала получает собственное событие."""
    if event.type == "message":
        for citation in event.data.get("citations", []):
            yield sse("citation", citation)
    yield sse(event.type, event.data)


class TurnStream:
    """Прокачивает ход в отдельной задаче и складывает события в очередь для одного читателя.

    Читатель может уйти, как браузер при обрыве соединения. Ход не принадлежит
    читателю: он доходит до конца, поэтому состояние и история остаются целыми.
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
            # Что-то бросило исключение вне графа. Это
            # попадает в лог, и читателю говорят об этом прямо.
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
        """Читатель ушёл. Ход продолжается; его события отбрасываются."""
        self._reading = False
        while not self._queue.empty():
            self._queue.get_nowait()

    async def read(self) -> AsyncIterator[Event | None]:
        """События по порядку; `None`, если долго ничего не
        приходило; заканчивается после последнего события."""
        while True:
            try:
                item = await asyncio.wait_for(self._queue.get(), HEARTBEAT_SECONDS)
            except TimeoutError:
                yield None
                continue
            if item is None:
                return
            yield item
