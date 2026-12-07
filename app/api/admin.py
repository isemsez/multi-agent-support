"""The admin routes: approvals waiting for a decision, tickets of the escalations."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from app.api.dependencies import get_service
from app.api.service import ChatService

router = APIRouter(prefix="/admin", tags=["admin"])
Service = Annotated[ChatService, Depends(get_service)]


class Decide(BaseModel):
    decision: Literal["approved", "rejected"]
    note: str | None = Field(default=None, max_length=1000)


@router.get("/approvals")
async def approvals(service: Service) -> list[dict[str, Any]]:
    return await service.approvals()


@router.post("/approvals/{approval_id}/decide")
async def decide(approval_id: UUID, payload: Decide, service: Service) -> dict[str, Any]:
    return await service.decide(approval_id, payload.decision, note=payload.note)


@router.get("/tickets")
async def tickets(
    service: Service,
    status: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    return await service.tickets(status=status)


@router.get("/tickets/{ticket_id}")
async def ticket(ticket_id: UUID, service: Service) -> dict[str, Any]:
    return await service.ticket(ticket_id)


@router.post("/tickets/{ticket_id}/release")
async def release_ticket(ticket_id: UUID, service: Service) -> dict[str, Any]:
    return await service.release_ticket(ticket_id)


@router.get("/observability")
async def observability(request: Request) -> dict[str, Any]:
    """Where to look at what happened: the dashboard, the traces, the raw counters."""
    settings = request.app.state.settings
    base = settings.grafana_url.rstrip("/")
    return {
        "grafana": f"{base}/d/{settings.grafana_dashboard}/",
        "phoenix": settings.phoenix_url if settings.tracing_enabled else None,
        "prometheus": settings.prometheus_url,
    }
