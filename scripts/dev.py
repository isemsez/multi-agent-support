"""Запускает всё, с чем разговаривают в разработке: mock-сервисы, приложение, воркер тени.

    uv run python scripts/dev.py               # until Ctrl+C
    uv run python scripts/dev.py --no-shadow   # without the worker that replays live turns

Postgres и Redis должны быть подняты (`make infra`); здесь схема базы доводится
    до последней миграции. Каждый сервис работает в собственном процессе и
    пишет в этот терминал, как писал бы в одиночку. Вывод включает токен admin:
    приложение печатает его, когда он не задан, и никогда не пишет в лог.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass

import httpx2
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app import bootstrap
from app.config import Settings
from app.runtime import run_async
from app.state.db import Database
from app.state.redis import wait_for_redis

MOCKS = (
    ("orders", "mocks.orders_service.main:create_app"),
    ("refunds", "mocks.refunds_service.main:create_app"),
)
READY_SECONDS = 60.0
STOP_SECONDS = 10


@dataclass
class Service:
    """Один сервис в собственном процессе."""

    name: str
    process: subprocess.Popen[bytes]
    #: Где он отвечает на `/healthz`, когда поднимется.
    port: int

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the mock services, the app and the shadow worker"
    )
    parser.add_argument("--no-shadow", action="store_true", help="leave the shadow worker out")
    args = parser.parse_args(argv)
    settings = Settings()
    if not run_async(ready(settings)):
        return 1
    started = [
        _start(name, command, port)
        for name, command, port in commands(settings, shadow=not args.no_shadow)
    ]
    try:
        if not _wait(started):
            return 1
        _where(settings, started)
        while all(service.process.poll() is None for service in started):
            time.sleep(0.5)
        for service in started:
            if service.process.poll() is not None:
                print(f"{service.name} exited with code {service.process.returncode}")
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for service in started:
            _stop(service)


async def ready(settings: Settings) -> bool:
    """Есть ли на месте то, что нужно сервисам? Заодно схема доводится до последней миграции."""
    try:
        await bootstrap.prepare(settings.database_url)
    except (DBAPIError, OSError) as error:
        print(
            f"Postgres does not answer at {settings.database_url.rsplit('@', 1)[-1]}:"
            " is it up (`make infra`)?",
            file=sys.stderr,
        )
        print(f"{type(error).__name__}: {str(error).splitlines()[0]}", file=sys.stderr)
        return False
    if not await wait_for_redis(settings.redis_url):
        print(
            f"Redis does not answer at {settings.redis_url}: is it up (`make infra`)?",
            file=sys.stderr,
        )
        return False
    db = Database.connect(settings.database_url, pool_size=1)
    try:
        async with db.session() as session:
            documents = await session.scalar(text("select count(*) from rag_documents"))
    finally:
        await db.dispose()
    if not documents:
        # Приложение всё равно запустится: правилам по
        # ключевым словам индекс не нужен. А ответам нужен.
        print("The knowledge base is not indexed yet: `make ingest` (it needs Ollama).")
    return True


def commands(settings: Settings, *, shadow: bool) -> list[tuple[str, list[str], int]]:
    """Что запускать и в каком порядке: сначала сервисы, затем то, что их вызывает."""
    mocks = [
        (
            name,
            ["-m", "uvicorn", factory, "--factory", "--host", "127.0.0.1", "--port", str(port)],
            port,
        )
        for (name, factory), port in zip(MOCKS, (8001, 8002), strict=True)
    ]
    app = ("app", ["-m", "app.server"], settings.app_port)
    worker = ("shadow", ["-m", "app.rollout.worker"], settings.shadow_port)
    return [*mocks, app, *([worker] if shadow else [])]


def _start(name: str, command: list[str], port: int) -> Service:
    """В собственной группе процессов: Ctrl+C достаётся этому скрипту
    и никому больше, а каждый сервис останавливается отсюда, по одному."""
    return Service(
        name,
        subprocess.Popen(
            [sys.executable, *command],
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        ),
        port,
    )


def _wait(started: Sequence[Service]) -> bool:
    """Пока каждый сервис не ответит на `/healthz`; сказать, какой не ответил."""
    deadline = time.monotonic() + READY_SECONDS
    with httpx2.Client(timeout=2.0) as client:
        while time.monotonic() < deadline:
            for service in started:
                if service.process.poll() is not None:
                    print(
                        f"{service.name} exited with code {service.process.returncode}",
                        file=sys.stderr,
                    )
                    return False
            if all(_alive(client, service.url) for service in started):
                return True
            time.sleep(0.25)
        silent = [service.name for service in started if not _alive(client, service.url)]
    print(f"not ready in {READY_SECONDS:.0f} s: {', '.join(silent)}", file=sys.stderr)
    return False


def _alive(client: httpx2.Client, url: str) -> bool:
    try:
        return client.get(f"{url}/healthz").status_code == 200
    except httpx2.HTTPError:
        return False


def _where(settings: Settings, started: Sequence[Service]) -> None:
    """Где что находится, когда всё поднялось."""
    print()
    for service in started:
        print(f"  {service.name:<8} {service.url}")
    print(f"  {'admin':<8} http://127.0.0.1:{settings.app_port}/admin")
    if settings.tracing_enabled:
        print(f"  {'traces':<8} {settings.phoenix_url}")
    print()


def _stop(service: Service) -> None:
    """Дать сервису выключиться, как он выключился бы сам; заставить, если не станет."""
    if service.process.poll() is not None:
        return
    if os.name == "nt":
        # Ctrl+Break идёт его собственной группе: Python читает его как KeyboardInterrupt.
        service.process.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        service.process.terminate()
    try:
        service.process.wait(timeout=STOP_SECONDS)
    except subprocess.TimeoutExpired:
        service.process.kill()


if __name__ == "__main__":
    raise SystemExit(main())
