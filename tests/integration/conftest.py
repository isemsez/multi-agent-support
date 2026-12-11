"""Fixtures for integration tests: a fresh test database and a dedicated Redis index."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator

import pytest
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app import bootstrap
from app.config import Settings
from app.runtime import run_async
from app.state.db import Base, Database
from app.state.redis import create_redis

TEST_DATABASE = "support_bot_test"
TEST_REDIS_DB = 15


def database_url_for_tests() -> str:
    """A separate database, so tests never touch the development data."""
    if os.environ.get("TEST_DATABASE_URL"):
        return os.environ["TEST_DATABASE_URL"]
    base = Settings(_env_file=None).database_url
    return base.rsplit("/", 1)[0] + "/" + TEST_DATABASE


def test_redis_url() -> str:
    if os.environ.get("TEST_REDIS_URL"):
        return os.environ["TEST_REDIS_URL"]
    base = Settings(_env_file=None).redis_url
    return base.rsplit("/", 1)[0] + f"/{TEST_REDIS_DB}"


async def recreate_database(admin_url: str, name: str) -> None:
    engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as connection:
            await connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            await connection.execute(text(f'CREATE DATABASE "{name}"'))
    finally:
        await engine.dispose()


@pytest.fixture(scope="session")
def test_db_url() -> Iterator[str]:
    """Drop and rebuild the test database from migrations, then add the checkpoint tables.

    `TEST_DATABASE_URL` and `TEST_REDIS_URL` put both elsewhere — another database and another
    index — so that two runs of the suite can go at once without dropping each other's tables.
    """
    url = database_url_for_tests()
    admin_url, name = url.rsplit("/", 1)
    run_async(recreate_database(f"{admin_url}/postgres", name))
    run_async(bootstrap.prepare(url))
    yield url


@pytest.fixture(scope="session")
def empty_db_url(test_db_url: str) -> Iterator[str]:
    """A database with no schema, for the readiness checks."""
    admin_url, name = test_db_url.rsplit("/", 1)
    url = f"{admin_url}/{name}_empty"
    run_async(recreate_database(f"{admin_url}/postgres", f"{name}_empty"))
    yield url


@pytest.fixture
async def db(test_db_url: str) -> AsyncIterator[Database]:
    """A session factory on the test database, with every domain table emptied first."""
    database = Database.connect(test_db_url, pool_size=2)
    tables = ", ".join(table.name for table in Base.metadata.sorted_tables)
    async with database.engine.begin() as connection:
        await connection.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    yield database
    await database.dispose()


@pytest.fixture
async def redis_client() -> AsyncIterator[Redis]:
    redis = create_redis(test_redis_url())
    await redis.flushdb()
    yield redis
    await redis.flushdb()
    await redis.aclose()
