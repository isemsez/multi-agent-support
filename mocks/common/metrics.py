"""What a mock service counts, for the panels next to the numbers of the bot."""

from __future__ import annotations

from time import perf_counter
from typing import Any

from fastapi import FastAPI
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    GCCollector,
    Histogram,
    ProcessCollector,
    generate_latest,
)
from starlette.types import ASGIApp, Receive, Scope, Send

#: A mock answers in milliseconds; the buckets end at the timeout of the bot's client.
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)

#: Asked by probes and by Prometheus: counting them would count the monitoring, not the service.
QUIET = frozenset({"/healthz", "/metrics"})


class Metrics:
    """Requests and injected faults of one service, on a registry of its own."""

    def __init__(self, service: str, registry: CollectorRegistry | None = None) -> None:
        self.service = service
        self.registry = registry if registry is not None else CollectorRegistry()
        ProcessCollector(registry=self.registry)
        GCCollector(registry=self.registry)
        self.requests = Counter(
            "mock_requests_total",
            "Requests by route and status",
            ("service", "method", "route", "status"),
            registry=self.registry,
        )
        self.latency = Histogram(
            "mock_request_latency_seconds",
            "Time to answer a request",
            ("service", "route"),
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.chaos = Counter(
            "mock_chaos_hits_total",
            "Requests hit by an injected fault",
            ("service", "mode", "target"),
            registry=self.registry,
        )

    def hit(self, mode: str, target: str) -> None:
        """An injected fault fired."""
        self.chaos.labels(self.service, mode, target).inc()

    def install(self, app: FastAPI) -> None:
        """Count every request, and answer `/metrics` with what was counted."""
        app.add_middleware(_Counted, metrics=self)

        @app.get("/metrics", include_in_schema=False)
        async def metrics() -> Response:
            return Response(generate_latest(self.registry), media_type=CONTENT_TYPE_LATEST)


class _Counted:
    """Pure ASGI, as in the application: the response body is not wrapped or buffered."""

    def __init__(self, app: ASGIApp, *, metrics: Metrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in QUIET:
            await self.app(scope, receive, send)
            return
        started = perf_counter()
        status = 500

        async def counted(message: Any) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, counted)
        finally:
            # The route, not the URL: an order id is not a series of its own.
            route = getattr(scope.get("route"), "path", None) or str(scope["path"])
            service = self.metrics.service
            self.metrics.requests.labels(service, scope["method"], route, status).inc()
            self.metrics.latency.labels(service, route).observe(perf_counter() - started)
