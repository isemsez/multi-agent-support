"""Маршруты диалогов: создать диалог, вести его, прочитать, начать заново."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.api.dependencies import client_ip, get_service
from app.api.service import ChatService, Turn
from app.api.sse import TurnStream, wire_event

router = APIRouter(prefix="/api/conversations", tags=["conversations"])
Service = Annotated[ChatService, Depends(get_service)]

#: Достаточно длинно для подробного запроса; достаточно коротко, чтобы каждый промпт был небольшим.
MAX_MESSAGE_CHARS = 2000
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
#: Строка-комментарий: показывать нечего, но прокси и браузеры держат соединение открытым.
KEEP_ALIVE = ": keep-alive\n\n"


class CreateConversation(BaseModel):
    #: Идентификатор клиента в сервисах. Без него диалог получает случайное имя.
    user_id: str | None = Field(default=None, min_length=1, max_length=128)
    locale: Literal["ru"] = "ru"


class SendMessage(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)

    @field_validator("text")
    @classmethod
    def not_blank(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("the message is empty")
        return text


@router.post("", status_code=201)
async def create(
    payload: CreateConversation,
    request: Request,
    service: Service,
) -> dict[str, Any]:
    conversation = await service.create(
        user_id=payload.user_id, ip=client_ip(request), locale=payload.locale
    )
    return {"id": conversation.id, "created_at": conversation.created_at}


@router.post("/{conversation_id}/messages")
async def send(
    conversation_id: UUID,
    payload: SendMessage,
    request: Request,
    service: Service,
) -> StreamingResponse:
    # Проверки выполняются до открытия потока: отказ приходит обычным JSON-ответом.
    turn = await service.start(conversation_id, payload.text, ip=client_ip(request))
    return StreamingResponse(_stream(turn), media_type="text/event-stream", headers=STREAM_HEADERS)


@router.get("/{conversation_id}")
async def state(conversation_id: UUID, service: Service) -> dict[str, Any]:
    return await service.state(conversation_id)


@router.post("/{conversation_id}/reset")
async def reset(conversation_id: UUID, service: Service) -> dict[str, Any]:
    return await service.reset(conversation_id)


async def _stream(turn: Turn) -> AsyncIterator[str]:
    stream = TurnStream(turn.events())
    try:
        async for event in stream.read():
            if event is None:
                yield KEEP_ALIVE
            else:
                for chunk in wire_event(event):
                    yield chunk
    finally:
        # Браузер ушёл. Ход — нет: он завершается в собственной задаче.
        stream.detach()
