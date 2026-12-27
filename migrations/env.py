"""Окружение Alembic: URL и метаданные берутся из приложения."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from app.config import Settings
from app.runtime import selector_loop_factory
from app.state import models  # noqa: F401  (registers the tables on the metadata)
from app.state.db import Base

# LangGraph владеет ими через PostgresSaver.setup(); миграции их не трогают.
LANGGRAPH_TABLES = frozenset(
    {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}
)

config = context.config
if config.config_file_name is not None and config.get_main_option("skip_logging_config") != "true":
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# Вызывающий код может закрепить базу данных (запуск, тесты); иначе
# CLI берёт URL из настроек приложения. Явный URL не переопределяется
# никогда — иначе прогон тестов мигрировал бы базу разработки.
if not config.get_main_option("sqlalchemy.url"):
    settings = Settings()
    config.set_main_option("sqlalchemy.url", settings.database_url.replace("%", "%%"))
target_metadata = Base.metadata


def include_object(
    obj: object, name: str | None, type_: str, reflected: bool, compare_to: object
) -> bool:
    return not (type_ == "table" and name in LANGGRAPH_TABLES)


def run_migrations_offline() -> None:
    """Миграции без живого подключения к базе: SQL выводится в stdout."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        include_object=include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    # Драйверу базы данных на Windows нужен селекторный цикл.
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(run_async_migrations(), loop_factory=selector_loop_factory)
        return
    # Alembic можно вызвать изнутри работающего цикла (запуск приложения, тесты).
    # Там новый цикл не запустить, поэтому миграция идёт в отдельном потоке.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(
            asyncio.run, run_async_migrations(), loop_factory=selector_loop_factory
        ).result()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
