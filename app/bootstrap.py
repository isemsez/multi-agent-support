"""Создать схему базы данных: миграции Alembic, затем таблицы чекпоинтов LangGraph.

Использование: `python -m app.bootstrap` (также `make migrate`). Само
приложение никогда не мигрирует при запуске — так безопасно работать
нескольким копиям; `/readyz` лишь проверяет, что схема на месте.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.config import get_settings
from app.runtime import run_async

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


def alembic_config(database_url: str) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    # Логирование остаётся за приложением; env.py принимает тот же переключатель.
    config.set_main_option("skip_logging_config", "true")
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return config


def run_migrations(database_url: str) -> None:
    command.upgrade(alembic_config(database_url), "head")


async def setup_checkpointer(dsn: str) -> None:
    """Создать или обновить таблицы чекпоинтов. Идемпотентно."""
    async with AsyncPostgresSaver.from_conn_string(dsn) as saver:
        await saver.setup()


#: Сколько `/readyz` может ждать ответа от базы данных. Проба, которая зависла, — не проба.
PROBE_TIMEOUT_SECONDS = 3


async def schema_status(database_url: str) -> dict[str, Any]:
    """Что сообщает `/readyz`: стоит ли схема на
    голове миграций и на месте ли таблицы чекпоинтов."""
    engine = create_async_engine(
        database_url, connect_args={"connect_timeout": PROBE_TIMEOUT_SECONDS}
    )
    try:
        async with engine.connect() as connection:
            # Сначала посмотреть, потом запрашивать:
            # отсутствие таблицы не должно отравить транзакцию.
            rows = await connection.execute(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name = ANY(:names)"
                ),
                {"names": [*CHECKPOINT_TABLES, "alembic_version"]},
            )
            present = {row[0] for row in rows}
            version: str | None = None
            if "alembic_version" in present:
                version = (
                    await connection.execute(text("SELECT version_num FROM alembic_version"))
                ).scalar_one_or_none()
    finally:
        await engine.dispose()
    head = ScriptDirectory.from_config(alembic_config(database_url)).get_current_head()
    return {
        "alembic_version": version,
        "head": head,
        "migrations_applied": version == head,
        "checkpoints_ready": set(CHECKPOINT_TABLES) <= present,
    }


async def prepare(database_url: str) -> dict[str, Any]:
    """Прогнать миграции схемы, создать таблицы чекпоинтов и сообщить итоговый статус."""
    run_migrations(database_url)
    await setup_checkpointer(database_url.replace("+psycopg", "", 1))
    return await schema_status(database_url)


def main() -> int:
    settings = get_settings()
    status = run_async(prepare(settings.database_url))
    ready = status["migrations_applied"] and status["checkpoints_ready"]
    print(f"schema {settings.database_url.split('@')[-1]}: {status}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
