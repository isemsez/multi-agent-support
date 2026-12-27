"""Общие фикстуры."""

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


# Асинхронный драйвер psycopg не работает на стандартном цикле Proactor в Windows.
@pytest.fixture
def _asyncio_loop_factory():
    return selector_loop_factory


@pytest.fixture
def settings() -> Settings:
    """Настройки для тестов: без файла `.env`, тестовое окружение."""
    reset_settings()
    cfg = Settings(_env_file=None, environment="test")
    yield cfg
    reset_settings()


@pytest.fixture
def mock_apps(tmp_path: Any) -> MockApps:
    """Mock-сервисы внутри процесса с замороженными
    часами и состоянием файлов во временном каталоге."""
    return MockApps(Path(tmp_path) / "state")


class LogLines:
    """Что процесс записал в лог, как прочитал бы сборщик логов."""

    def __init__(self, capsys: pytest.CaptureFixture[str]) -> None:
        self._capsys = capsys

    def read(self) -> list[dict[str, Any]]:
        """Строки с последнего чтения, в JSON: по объекту на строку."""
        return [json.loads(line) for line in self._capsys.readouterr().out.splitlines()]

    def text(self) -> str:
        """Строки с последнего чтения, как записаны: для формата без JSON."""
        return self._capsys.readouterr().out


@pytest.fixture
def logged(capsys: pytest.CaptureFixture[str]) -> Iterator[LogLines]:
    """Логи пишутся в stdout в JSON через настоящий конвейер; потом всё возвращается на место.

    Тест, которому нужен другой уровень или формат, вызывает `configure_logging` снова.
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
    # Ничто в тестовом прогоне не настраивает structlog
    # дольше одного теста: умолчания остаются в силе.
    structlog.reset_defaults()
