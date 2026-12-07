"""What every route may ask for: the shared objects, the service, the administrator's token."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Request

from app.api.errors import ApiError
from app.api.service import ChatService
from app.context import AppContext


def get_context(request: Request) -> AppContext:
    context: AppContext | None = getattr(request.app.state, "context", None)
    if context is None:
        raise ApiError(503, "starting", "Приложение ещё запускается.")
    return context


def get_service(request: Request) -> ChatService:
    context = get_context(request)
    return ChatService(context, now=context.clock)


def client_ip(request: Request) -> str | None:
    """Who is talking. Behind a proxy the first forwarded address is the customer's."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()[:64] or None
    return request.client.host[:64] if request.client else None


def require_admin(request: Request, context: Annotated[AppContext, Depends(get_context)]) -> str:
    """The admin routes exist only with the feature on, and answer only to the token."""
    settings = context.settings
    token = settings.admin_token.get_secret_value() if settings.admin_token else None
    if not settings.admin_enabled or not token:
        raise ApiError(404, "not_found", "Не найдено.")
    supplied = request.headers.get("x-admin-token") or _bearer(request.headers.get("authorization"))
    if not supplied or not secrets.compare_digest(supplied.encode(), token.encode()):
        raise ApiError(401, "unauthorized", "Нужен токен администратора.")
    return supplied


def _bearer(header: str | None) -> str | None:
    if header is None:
        return None
    scheme, _, value = header.partition(" ")
    return value.strip() if scheme.lower() == "bearer" else None
