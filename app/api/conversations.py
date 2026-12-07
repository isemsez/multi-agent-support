"""The conversation routes: create one, talk to it, read it, start over."""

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

#: Long enough for a detailed request; short enough to keep every prompt small.
MAX_MESSAGE_CHARS = 2000
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
#: A comment line: nothing to show, but proxies and browsers keep the connection open.
KEEP_ALIVE = ": keep-alive\n\n"


class CreateConversation(BaseModel):
    #: The customer's identifier in the services. Without it the dialogue gets a random name.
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
    # The checks run before the stream opens: a refusal is an ordinary JSON answer.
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
        # The browser is gone. The turn is not: it finishes in its own task.
        stream.detach()
