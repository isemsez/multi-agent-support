"""FastAPI application factory."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import PathLike
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import structlog
from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError
from starlette.types import ASGIApp, Receive, Scope, Send
from structlog.contextvars import bind_contextvars, unbind_contextvars

from app.api import admin, conversations, rollout
from app.api.dependencies import require_admin
from app.api.errors import ApiError, error_body
from app.bootstrap import schema_status
from app.config import Settings, get_settings
from app.context import AppContext, open_context

log = structlog.get_logger(__name__)

API_TITLE = "Multi-Agent Support Resolution"
WEB_DIR = Path(__file__).resolve().parent / "web"
#: Asked by probes every few seconds: a line each time would be all there is to read.
QUIET_PATHS = frozenset({"/healthz", "/readyz", "/metrics"})


class HealthResponse(BaseModel):
    status: str
    version: str


def create_app(settings: Settings | None = None, *, context: AppContext | None = None) -> FastAPI:
    """The application. Tests hand in a context built from fakes; production builds its own."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if context is not None:
            app.state.context = context
            yield
            return
        async with open_context(settings) as built:
            app.state.context = built
            yield

    app = FastAPI(title=API_TITLE, version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(RequestLog)
    app.include_router(conversations.router)
    # Every admin route asks for the token; with the feature off the whole router is not there.
    for guarded in (admin.router, rollout.router):
        app.include_router(guarded, dependencies=[Depends(require_admin)])

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, error: ApiError) -> JSONResponse:
        return JSONResponse(error_body(error.code, error.message), status_code=error.status_code)

    @app.get("/metrics", include_in_schema=False)
    async def metrics(request: Request) -> Response:
        """What Prometheus reads: the counters of the application, from a registry of its own."""
        built: AppContext | None = getattr(request.app.state, "context", None)
        if built is None:
            return Response("", status_code=503)
        return Response(generate_latest(built.obs.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/healthz", response_model=HealthResponse, include_in_schema=False)
    async def healthz() -> HealthResponse:
        return HealthResponse(status="ok", version=app.version)

    @app.get("/readyz", include_in_schema=False)
    async def readyz(request: Request) -> JSONResponse:
        """Ready when the schema is in place. The rest is reported; a lack of it is a warning."""
        built: AppContext | None = getattr(request.app.state, "context", None)
        if built is None:
            return JSONResponse({"status": "starting"}, status_code=503)
        report: dict[str, Any] = {}
        try:
            report["schema"] = await schema_status(settings.database_url)
            ready = bool(
                report["schema"]["migrations_applied"] and report["schema"]["checkpoints_ready"]
            )
        except (SQLAlchemyError, OSError):
            # A database that cannot be asked is a database that is not there.
            report["database"] = "down"
            ready = False
        if built.redis is not None:
            report["redis"] = "up" if await _answers(built) else "down"
        report["llm"] = "configured" if settings.llm_api_key else "not_configured"
        report["status"] = "ok" if ready else "not_ready"
        return JSONResponse(report, status_code=200 if ready else 503)

    if WEB_DIR.is_dir():
        app.mount("/static", RevalidatedStatic(directory=WEB_DIR), name="static")

        @app.get("/", include_in_schema=False)
        async def chat() -> FileResponse:
            return _page(WEB_DIR / "index.html")

        @app.get("/admin", include_in_schema=False)
        async def admin_page() -> FileResponse:
            return _page(WEB_DIR / "admin.html")

    return app


class RequestLog:
    """One line per request, written when the response is over.

    Pure ASGI, not a `BaseHTTPMiddleware`: that one buffers the body, and the events of a turn
    are a stream. The line names the route, not the URL, so that an id is not what is logged.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in QUIET_PATHS:
            await self.app(scope, receive, send)
            return
        # Everything logged while the request runs says which request it was.
        bind_contextvars(request_id=uuid4().hex[:12])
        started = perf_counter()
        status = 500

        async def counted(message: Any) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, counted)
        except Exception:
            log.exception("http.failed", method=scope["method"], path=_route(scope), status=status)
            raise
        finally:
            log.info(
                "http.request",
                method=scope["method"],
                path=_route(scope),
                status=status,
                duration_ms=round((perf_counter() - started) * 1000),
            )
            unbind_contextvars("request_id")


def _route(scope: Scope) -> str:
    """The path pattern a request matched, once the router has matched it."""
    return getattr(scope.get("route"), "path", None) or str(scope.get("path", ""))


class RevalidatedStatic(StaticFiles):
    """Static files the browser must check before it reuses them.

    Assets change with a deploy. Without this, a browser may keep running the old script
    after the page has been reloaded.
    """

    def file_response(
        self,
        full_path: str | PathLike[str],
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _page(path: Path) -> FileResponse:
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


async def _answers(context: AppContext) -> bool:
    assert context.redis is not None
    try:
        return bool(await context.redis.ping())
    except RedisError:
        return False
