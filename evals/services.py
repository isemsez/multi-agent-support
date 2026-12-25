"""The mock services of an eval run: started for it, reset for every case, stopped after it.

They are the real services over real HTTP — with the timeouts that only a socket has. What is
the developer's is left alone: the ports of `make mocks`, the state under `data/mock`, the token
in `.env`. The run owns a state directory of its own, a token of its own, and one Redis index
for what its services remember of the requests they served.
"""

from __future__ import annotations

import asyncio
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Protocol

import httpx2
import structlog

from app.config import Settings
from evals.cases import Fault

log = structlog.get_logger(__name__)

SERVICES: tuple[tuple[str, str], ...] = (
    ("orders", "mocks.orders_service.main:create_app"),
    ("refunds", "mocks.refunds_service.main:create_app"),
)
#: A Redis index of its own: 0 is the application's, 15 the tests'.
REDIS_INDEX = 13
READY_TIMEOUT_SECONDS = 60.0


class ServicesError(Exception):
    """The services could not be started, or one of them refused what the run asked of it."""


class Services(Protocol):
    """What a run needs of the mock services. A run starts real ones; a test brings its own."""

    @property
    def orders_url(self) -> str: ...

    @property
    def refunds_url(self) -> str: ...

    async def start(self) -> None: ...

    async def reset(self) -> None: ...

    async def put(self, fault: Fault) -> None: ...

    async def faults(self, service: str) -> list[dict[str, Any]]: ...

    async def stop(self) -> None: ...


class MockServices:
    def __init__(self, settings: Settings, *, directory: Path | None = None) -> None:
        self._settings = settings
        self._own = directory is None
        self._directory = directory or Path(tempfile.mkdtemp(prefix="support-eval-"))
        self._token = secrets.token_urlsafe(24)
        self._processes: list[subprocess.Popen[bytes]] = []
        self.urls: dict[str, str] = {}

    @property
    def orders_url(self) -> str:
        return self.urls["orders"]

    @property
    def refunds_url(self) -> str:
        return self.urls["refunds"]

    async def start(self) -> None:
        ports = {name: _free_port() for name, _ in SERVICES}
        self.urls = {name: f"http://127.0.0.1:{port}" for name, port in ports.items()}
        environment = {
            **os.environ,
            "MOCK_STATE_DIR": str(self._directory),
            "MOCK_ADMIN_TOKEN": self._token,
            "MOCK_REDIS_URL": _redis_index(self._settings.redis_url),
            "MOCK_ORDERS_SERVICE_URL": self.urls["orders"],
        }
        self._directory.mkdir(parents=True, exist_ok=True)
        for name, factory in SERVICES:
            # Starting a process takes longer than an event loop likes to wait.
            self._processes.append(
                await asyncio.to_thread(
                    _spawn, factory, ports[name], environment, self._directory / f"{name}.log"
                )
            )
        await self._wait_ready()

    async def reset(self) -> None:
        """Both services as their seed has them, with every fault taken out."""
        for name in self.urls:
            await self._call(name, "DELETE", "/chaos")
            await self._call(name, "POST", "/admin/reset")

    async def put(self, fault: Fault) -> None:
        """A fault into one service, next to those it already holds."""
        rule = {
            "target": fault.op,
            "mode": fault.mode,
            "scope": fault.scope,
            "latency_ms": fault.latency_ms,
            "times": fault.times,
        }
        await self._call(
            fault.service, "POST", "/chaos", {"rules": [*await self.faults(fault.service), rule]}
        )

    async def faults(self, service: str) -> list[dict[str, Any]]:
        """The faults a service still holds. A one-shot fault that struck is gone from here."""
        answer = await self._call(service, "GET", "/chaos")
        return [dict(rule) for rule in answer.get("rules", [])]

    async def stop(self) -> None:
        for process in self._processes:
            if process.poll() is None:
                process.terminate()
        for process in self._processes:
            try:
                await asyncio.wait_for(asyncio.to_thread(process.wait), timeout=10)
            except TimeoutError:
                process.kill()
        self._processes = []
        if self._own:
            shutil.rmtree(self._directory, ignore_errors=True)

    # --- Internals ---

    async def _wait_ready(self) -> None:
        deadline = time.monotonic() + READY_TIMEOUT_SECONDS
        async with httpx2.AsyncClient(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if any(process.poll() is not None for process in self._processes):
                    raise ServicesError(self._said())
                answers = await asyncio.gather(
                    *(client.get(f"{url}/healthz") for url in self.urls.values()),
                    return_exceptions=True,
                )
                if all(
                    isinstance(answer, httpx2.Response) and answer.status_code == 200
                    for answer in answers
                ):
                    return
                await asyncio.sleep(0.25)
        raise ServicesError(f"not ready in {READY_TIMEOUT_SECONDS:.0f} s. {self._said()}")

    def _said(self) -> str:
        """What the services wrote, for when one of them would not start."""
        lines = []
        for name in self.urls:
            path = self._directory / f"{name}.log"
            if path.is_file():
                lines.append(f"{name}: {path.read_text(encoding='utf-8', errors='replace')[-600:]}")
        return "\n".join(lines) or "the services wrote nothing"

    async def _call(
        self, service: str, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            async with httpx2.AsyncClient(timeout=30.0) as client:
                response = await client.request(
                    method,
                    f"{self.urls[service]}{path}",
                    json=body,
                    headers={"X-Admin-Token": self._token},
                )
        except httpx2.HTTPError as error:
            raise ServicesError(f"{service} did not answer {method} {path}: {error}") from error
        if response.status_code != 200:
            raise ServicesError(f"{service} refused {method} {path}: {response.status_code}")
        return response.json() if response.content else {}


def _spawn(
    factory: str, port: int, environment: dict[str, str], log: Path
) -> subprocess.Popen[bytes]:
    """One service in a process of its own, writing what it has to say into `log`."""
    # No console of their own on Windows. The check stands as an `if`: mypy reads it on every
    # platform, and the attribute exists on Windows only.
    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NO_WINDOW
    with log.open("wb") as output:
        return subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                factory,
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
                "--no-access-log",
            ],
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )


def _free_port() -> int:
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        return int(held.getsockname()[1])


def _redis_index(url: str | None) -> str:
    """The Redis the settings name, at the index of the eval run."""
    base = (url or "redis://localhost:6379/0").rsplit("/", 1)[0]
    return f"{base}/{REDIS_INDEX}"
