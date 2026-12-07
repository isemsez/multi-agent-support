"""Shared fixtures."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import structlog

from app.config import Settings, reset_settings
from app.observability.logging import configure_logging
from app.runtime import selector_loop_factory
from tests.helpers import MockApps


# psycopg's async driver cannot run on the default Proactor loop of Windows.
@pytest.fixture
def _asyncio_loop_factory():
    return selector_loop_factory


@pytest.fixture
def settings() -> Settings:
    """Settings for tests: no `.env` file, test environment."""
    reset_settings()
    cfg = Settings(_env_file=None, environment="test")
    yield cfg
    reset_settings()


@pytest.fixture
def mock_apps(tmp_path: Any) -> MockApps:
    """In-process mock services with frozen clock and file state in a temporary directory."""
    return MockApps(Path(tmp_path) / "state")


class LogLines:
    """What the process wrote to the log, as a log collector would read it."""

    def __init__(self, capsys: pytest.CaptureFixture[str]) -> None:
        self._capsys = capsys

    def read(self) -> list[dict[str, Any]]:
        """The lines since the last read, as JSON: one object per line."""
        return [json.loads(line) for line in self._capsys.readouterr().out.splitlines()]

    def text(self) -> str:
        """The lines since the last read, as written: for the format that is not JSON."""
        return self._capsys.readouterr().out


@pytest.fixture
def logged(capsys: pytest.CaptureFixture[str]) -> Iterator[LogLines]:
    """Logs are written as JSON to stdout, through the real pipeline; all is put back afterwards.

    A test that needs another level or format calls `configure_logging` again.
    """
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    configure_logging("INFO")
    yield LogLines(capsys)
    for added in list(root.handlers):
        if added not in handlers:
            root.removeHandler(added)
            added.close()
    for kept in handlers:
        root.addHandler(kept)
    root.setLevel(level)
    # Nothing in a test run configures structlog for longer than one test: the defaults stand.
    structlog.reset_defaults()
