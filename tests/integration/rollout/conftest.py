"""Releases over real storage: the variants as shipped, flags in Postgres, their cache in Redis."""

from __future__ import annotations

import pytest
from redis.asyncio import Redis

from app.rollout.flags import ReleaseFlags
from app.rollout.releases import Releases
from app.rollout.variants import Variants
from app.state.db import Database
from app.state.redis import FlagCache
from tests.integration.orchestrator.conftest import Harness
from tests.integration.orchestrator.conftest import harness as harness

__all__ = ["Harness", "flags", "harness", "releases"]


@pytest.fixture
def flags(db: Database, redis_client: Redis) -> ReleaseFlags:
    return ReleaseFlags(db, FlagCache(redis_client))


@pytest.fixture
def releases(flags: ReleaseFlags, harness: Harness) -> Releases:
    """The releases of a running process: every variant checked against what exists."""
    return Releases(Variants.load(), flags, harness.runtime)
