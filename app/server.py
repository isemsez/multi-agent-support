"""Start the application: `python -m app.server` (also `make app`).

On Windows, uvicorn runs the Proactor loop by default, and the Postgres driver refuses to work
on it. uvicorn makes the loop before it loads the application, so the loop it should make is
handed to it here, by import path.
"""

from __future__ import annotations

import asyncio

import uvicorn

from app.config import get_settings
from app.observability.logging import configure_logging

#: Uvicorn needs the application as an import path: it loads it after the loop exists.
APPLICATION = "app.main:create_app"
#: The loop uvicorn makes, as an import path: the kind psycopg and Redis can work on.
LOOP = "app.server:new_loop"


def new_loop() -> asyncio.AbstractEventLoop:
    return asyncio.SelectorEventLoop()


def main() -> int:
    settings = get_settings()
    # Logging is configured here, once, and uvicorn is told not to touch it: its own lines
    # then reach the same formatter as the application's, in the same shape.
    configure_logging(settings.log_level, console=settings.log_format == "console")
    uvicorn.run(
        APPLICATION,
        factory=True,
        host=settings.app_host,
        port=settings.app_port,
        log_config=None,
        log_level=settings.log_level.lower(),
        # Requests are logged by the application, with the route and the time they took.
        access_log=False,
        loop=LOOP,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
