"""Запуск приложения: `python -m app.server` (также `make app`).

В Windows uvicorn по умолчанию запускает цикл Proactor, и драйвер
Postgres отказывается на нём работать. Поскольку uvicorn создаёт цикл
до загрузки приложения, нужный цикл передают ему здесь — импортом.
"""

from __future__ import annotations

import asyncio

import uvicorn

from app.config import get_settings
from app.observability.logging import configure_logging

#: Uvicorn нужен путь импорта приложения: приложение загружается, когда цикл уже существует.
APPLICATION = "app.main:create_app"
#: Цикл, который создаёт uvicorn, в виде пути импорта:
#: такой, на котором умеют работать psycopg и Redis.
LOOP = "app.server:new_loop"


def new_loop() -> asyncio.AbstractEventLoop:
    return asyncio.SelectorEventLoop()


def main() -> int:
    settings = get_settings()
    # Логирование настраивается здесь, один раз, а uvicorn просят его не трогать. Тогда собственные
    # строки uvicorn попадают к тому же форматтеру, что и строки приложения, и в том же виде.
    configure_logging(settings.log_level, console=settings.log_format == "console")
    uvicorn.run(
        APPLICATION,
        factory=True,
        host=settings.app_host,
        port=settings.app_port,
        log_config=None,
        log_level=settings.log_level.lower(),
        # Запросы пишет в лог само приложение: с маршрутом и временем выполнения.
        access_log=False,
        loop=LOOP,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
