"""Помощники уровня процесса: цикл событий и запуск асинхронного кода."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Coroutine
from typing import Any


def selector_loop_factory() -> asyncio.AbstractEventLoop:
    """Цикл событий, который подходит каждой зависимости на каждой платформе.

    В Windows цикл Proactor по умолчанию несовместим с асинхронным драйвером psycopg. Поэтому
    всё, что заводит собственный цикл (миграции, скрипты, тесты), использует эту фабрику. Сервер
    так не может: uvicorn делает свой цикл, и `app.server` говорит ему, какой цикл создавать.
    """
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy().new_event_loop()
    return asyncio.new_event_loop()


def run_async[T](coroutine: Coroutine[Any, Any, T]) -> T:
    """`asyncio.run` на цикле, который может использовать драйвер базы данных."""
    return asyncio.run(coroutine, loop_factory=selector_loop_factory)
