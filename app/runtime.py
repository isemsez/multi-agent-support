"""Process-level runtime helpers."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Coroutine
from typing import Any


def selector_loop_factory() -> asyncio.AbstractEventLoop:
    """Event loop that works for every dependency on every platform.

    On Windows the default Proactor loop is incompatible with psycopg's async driver, so anything
    that starts its own loop (migrations, scripts, tests) uses this factory. The server cannot use
    it, because uvicorn makes its own loop: `app.server` tells uvicorn which loop to make.
    """
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy().new_event_loop()
    return asyncio.new_event_loop()


def run_async[T](coroutine: Coroutine[Any, Any, T]) -> T:
    """`asyncio.run` on a loop that the database driver can use."""
    return asyncio.run(coroutine, loop_factory=selector_loop_factory)
