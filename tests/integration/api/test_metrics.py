"""Prometheus читает то, что насчитало приложение; каждый запрос оставляет одну свою строку."""

from __future__ import annotations

import json

import pytest

from tests.conftest import LogLines
from tests.integration.api.conftest import ADMIN, Api
from tests.integration.orchestrator.conftest import routes

pytestmark = pytest.mark.integration

MESSAGES_PATH = "/api/conversations/{conversation_id}/messages"


async def test_metrics_shows_the_counters_of_the_application(api: Api) -> None:
    conversation = await api.create()
    routes(api.harness.llm, "order_status", "other")
    await api.send(conversation, "Где заказ ORD-1001?")

    response = await api.client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=")
    body = response.text
    assert (
        'support_turns_total{intent="order_status",outcome="answered",variant="stable"} 1.0' in body
    )
    assert 'support_tool_calls_total{error_code="none",status="ok",tool="get_order"} 1.0' in body
    # Только реестр приложения: ничего из того, что библиотека положила в стандартный.
    assert "python_info" not in body
    assert body.count("# TYPE support_turns_total") == 1


async def test_metrics_is_served_before_any_turn_and_is_still_the_right_shape(api: Api) -> None:
    response = await api.client.get("/metrics")

    assert response.status_code == 200
    assert "# TYPE support_turns_total counter" in response.text


async def test_every_request_leaves_one_line_naming_its_route(api: Api, logged: LogLines) -> None:
    conversation = await api.create()
    routes(api.harness.llm, "order_status", "other")
    await api.send(conversation, "Где заказ ORD-1001, код СЕКРЕТНОЕСЛОВО?")

    await api.client.get("/readyz")
    lines = logged.read()
    requests = [line for line in lines if line["event"] == "http.request"]

    # Маршрут, а не URL: строка не про идентификатор диалога.
    assert [(line["method"], line["path"], line["status"]) for line in requests] == [
        ("POST", "/api/conversations", 201),
        ("POST", MESSAGES_PATH, 200),
    ]
    assert all(line["duration_ms"] >= 0 for line in requests)
    # Проверки не пишутся в лог: их дёргают каждые несколько
    # секунд, и в логе не осталось бы ничего другого.
    assert not any("readyz" in str(line.get("path")) for line in lines)
    # Строка хода и строка его запроса указывают, к какому запросу относятся.
    turn = next(line for line in lines if line["event"] == "turn.finished")
    assert turn["request_id"] == requests[-1]["request_id"]
    # И ничего из сказанного клиентом нет ни в одной строке.
    assert "СЕКРЕТНОЕСЛОВО" not in json.dumps(lines, ensure_ascii=False, default=str)


async def test_the_console_is_told_where_to_look(api: Api) -> None:
    response = await api.client.get("/admin/observability", headers=ADMIN)

    assert response.status_code == 200
    links = response.json()
    assert links["grafana"].endswith("/d/support-bot-overview/")
    assert links["prometheus"].startswith("http://")
    # В настройках теста никто не экспортирует трейсы: ссылка на пустую страницу обманывала бы.
    assert links["phoenix"] is None

    api.context.settings.tracing_enabled = True
    links = (await api.client.get("/admin/observability", headers=ADMIN)).json()
    assert links["phoenix"] == api.context.settings.phoenix_url
