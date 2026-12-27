from __future__ import annotations

import httpx2
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.context import startup_notes
from app.main import create_app
from tests.conftest import LogLines


async def test_healthz() -> None:
    app = create_app(Settings(_env_file=None, environment="test"))
    transport = httpx2.ASGITransport(app=app)
    async with (
        httpx2.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        response = await client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.1.0"}


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "postgresql+psycopg://support:support@localhost:5432/support_bot",
            "postgresql://support:support@localhost:5432/support_bot",
        ),
        ("postgresql://u:p@db:5432/x", "postgresql://u:p@db:5432/x"),
    ],
)
def test_checkpoint_dsn_drops_the_sqlalchemy_driver(url: str, expected: str) -> None:
    assert Settings(_env_file=None, database_url=url).checkpoint_dsn == expected


def test_the_start_says_what_is_missing_to_use_everything(logged: LogLines) -> None:
    """Без токена интерфейс оператора открывается, вход отвечает 404, и ничто
    не говорит почему. Запуск пишет, чего не хватает, чтобы пользоваться всем."""
    settings = Settings(_env_file=None, environment="test")
    assert (settings.llm_api_key, settings.admin_token) == (None, None)

    startup_notes(settings)

    hints = {line["event"]: line["hint"] for line in logged.read()}
    assert "DEEPSEEK_API_KEY" in hints["llm.not_configured"]
    assert "ADMIN_TOKEN" in hints["admin.not_configured"]

    # О том, что уже на месте, ничего не говорится, а
    # выключенному интерфейсу оператора токен не нужен.
    settings.admin_token = SecretStr("token")
    settings.admin_enabled = False
    startup_notes(settings)
    (line,) = logged.read()
    assert line["event"] == "llm.not_configured"

    settings.llm_api_key = SecretStr("key")
    settings.admin_enabled = True
    startup_notes(settings)
    assert logged.read() == []
