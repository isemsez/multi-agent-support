"""Helpers shared by tests: constants, in-process clients, mock service factories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
from fastapi import FastAPI
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.observability import Observability
from app.observability.metrics import Metrics
from app.observability.tracing import Tracing
from mocks.common import (
    ChaosRegistry,
    Clock,
    IdempotencyStore,
    InMemoryKeyValue,
    JsonStateStore,
)
from mocks.orders_service.book import OrderBook
from mocks.orders_service.main import SEED_PATH as ORDERS_SEED
from mocks.orders_service.main import OrdersServiceSettings
from mocks.orders_service.main import create_app as create_orders_app
from mocks.refunds_service.ledger import RefundLedger
from mocks.refunds_service.main import SEED_PATH as REFUNDS_SEED
from mocks.refunds_service.main import RefundsServiceSettings
from mocks.refunds_service.main import create_app as create_refunds_app
from mocks.refunds_service.upstream import OrdersUpstream

# Frozen clock for every mock service in tests. Ages in data/seed are relative to it.
FROZEN_NOW = "2026-06-01T12:00:00+00:00"
ADMIN_TOKEN = "test-admin-token"

ANYA = "cust_anya"
BORIS = "cust_boris"
VERA = "cust_vera"
GLEB = "cust_gleb"

SEED_ORDERS: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent.parent / "data" / "seed" / "orders.json").read_text(encoding="utf-8")
)["orders"]
ORDER_IDS = [row["id"] for row in SEED_ORDERS]
CUSTOMERS = [ANYA, BORIS, VERA, GLEB]


def asgi_client(app: FastAPI, base_url: str = "http://test") -> httpx2.AsyncClient:
    """HTTP client that calls an ASGI app in-process, without network."""
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url=base_url)


class ServiceRouter(httpx2.AsyncBaseTransport):
    """Carries requests to the in-process mock services, by port: 8001 orders, 8002 refunds.

    A port in `away` is nobody's: the connection is refused, as to a service that is down.
    """

    def __init__(
        self, orders: FastAPI, refunds: FastAPI, requests: list[str], *, away: int = 0
    ) -> None:
        self._orders = httpx2.ASGITransport(app=orders)
        self._refunds = httpx2.ASGITransport(app=refunds)
        self._requests = requests
        self._away = away

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self._requests.append(f"{request.method} {request.url.path}")
        if request.url.port == self._away:
            raise httpx2.ConnectError("Connection refused", request=request)
        if request.url.port == 8001:
            return await self._orders.handle_async_request(request)
        return await self._refunds.handle_async_request(request)


async def no_sleep(delay: float) -> None:
    """Retries do not wait in tests."""


class MockApps:
    """Factories for in-process mock services that share one in-memory key-value store.

    Every service gets the same frozen clock and state directory, so a service re-created from
    the same factories behaves like a restarted process.
    """

    def __init__(self, state_dir: Path) -> None:
        self.kv = InMemoryKeyValue()
        self.state_dir = state_dir
        self.clock = Clock.from_iso(FROZEN_NOW)
        self._env: dict[str, Any] = {
            "_env_file": None,
            "state_dir": state_dir,
            "redis_url": None,
            "admin_token": ADMIN_TOKEN,
            "chaos_enabled": True,
            "now_override": FROZEN_NOW,
        }

    def orders(
        self,
        chaos: ChaosRegistry | None = None,
        idempotency: Any = None,
        **overrides: Any,
    ) -> FastAPI:
        service_settings = OrdersServiceSettings(**{**self._env, **overrides})
        book = OrderBook.open(
            JsonStateStore(self.state_dir / "orders_state.json"), ORDERS_SEED, self.clock
        )
        store = idempotency if idempotency is not None else IdempotencyStore(self.kv, "orders")
        return create_orders_app(
            service_settings,
            book=book,
            idempotency=store,
            chaos=chaos or ChaosRegistry(timeout_seconds=0.2),
        )

    def refunds(
        self,
        orders_app: FastAPI | None = None,
        chaos: ChaosRegistry | None = None,
        idempotency: Any = None,
        **overrides: Any,
    ) -> FastAPI:
        service_settings = RefundsServiceSettings(**{**self._env, **overrides})
        ledger = RefundLedger.open(
            JsonStateStore(self.state_dir / "refunds_state.json"), REFUNDS_SEED, self.clock
        )
        store = idempotency if idempotency is not None else IdempotencyStore(self.kv, "refunds")
        upstream = (
            OrdersUpstream(asgi_client(orders_app, "http://orders"))
            if orders_app is not None
            else None
        )
        return create_refunds_app(
            service_settings,
            ledger=ledger,
            chaos=chaos or ChaosRegistry(timeout_seconds=0.2),
            idempotency=store,
            upstream=upstream,
        )


@dataclass(frozen=True)
class Sse:
    """One server-sent event as it arrived."""

    event: str
    data: Any


def parse_sse(body: str) -> list[Sse]:
    """The events of an SSE body. Comment lines, the keep-alive ones, are not events."""
    events: list[Sse] = []
    for block in body.split("\n\n"):
        name, data = "message", []
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: ") :]
            elif line.startswith("data: "):
                data.append(line[len("data: ") :])
        if data:
            events.append(Sse(name, json.loads("\n".join(data))))
    return events


def sse_events(events: list[Sse], name: str) -> list[Any]:
    return [event.data for event in events if event.event == name]


@dataclass
class Recorder:
    """Spans and counters kept in memory: what Phoenix and Prometheus would have got.

    Each has a registry and a tracer of its own, so a test reads exactly what it caused.
    """

    obs: Observability
    exporter: InMemorySpanExporter

    @classmethod
    def start(cls) -> Recorder:
        exporter = InMemorySpanExporter()
        tracing = Tracing(None, processor=SimpleSpanProcessor(exporter))
        tracing.start()
        return cls(Observability(tracing, Metrics()), exporter)

    async def stop(self) -> None:
        await self.obs.stop()

    def paths(self) -> list[str]:
        """Every finished span as its path from the root of its trace, in the order they ended.

        Spans end leaves first, so a parent may come later in the list than its children.
        """
        spans = self.exporter.get_finished_spans()
        by_id = {span.context.span_id: span for span in spans}

        def path(span: ReadableSpan) -> str:
            parent = by_id.get(span.parent.span_id) if span.parent is not None else None
            return f"{path(parent)}>{span.name}" if parent is not None else span.name

        return [path(span) for span in spans]

    def span(self, name: str) -> ReadableSpan:
        """The last span with this name."""
        found = [span for span in self.exporter.get_finished_spans() if span.name == name]
        assert found, f"no span {name!r} among {self.paths()}"
        return found[-1]

    def clear(self) -> None:
        self.exporter.clear()
