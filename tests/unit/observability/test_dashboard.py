"""Дашборд Grafana: на диске ровно то, что строит скрипт, и Grafana это читает."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from app.observability.metrics import INTENTS, OUTCOMES, REASONS

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "build_dashboard.py"


@pytest.fixture(scope="module")
def built() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_dashboard", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def panels(dashboard: dict[str, Any]) -> list[dict[str, Any]]:
    """Каждая панель, которая видна на дашборде, кроме строк."""
    return [panel for panel in dashboard["panels"] if panel["type"] != "row"]


def mappings(panel: dict[str, Any]) -> list[Any]:
    """Каждое сопоставление значений панели — в её
    значениях по умолчанию и в её переопределениях."""
    config = panel["fieldConfig"]
    found = [config["defaults"].get("mappings", [])]
    for override in config.get("overrides", []):
        for prop in override["properties"]:
            if prop["id"] == "mappings":
                found.append(prop["value"])
    return found


def test_the_dashboard_on_the_disk_is_the_one_the_script_builds(built: ModuleType) -> None:
    """Скрипт не запускается командой `make obs`: изменение
    без повторного запуска никогда не дошло бы до Grafana."""
    on_disk = json.loads(
        (SCRIPT.parents[1] / "infra/grafana/dashboards/support-bot-overview.json").read_text(
            encoding="utf-8"
        )
    )

    assert on_disk == built.DASHBOARD


def test_every_value_mapping_is_a_list(built: ModuleType) -> None:
    """Один маппинг значений без списка оставляет таблице надпись `refused` там, где должно
    быть «отказ». Grafana читает список маппингов; всё остальное она молча пропускает."""
    for panel in panels(built.DASHBOARD):
        for mapping in mappings(panel):
            assert isinstance(mapping, list), panel["title"]
            for item in mapping:
                assert item["type"] == "value", panel["title"]


def test_bars_numbers_and_tables_read_one_value_per_series(built: ModuleType) -> None:
    """Столбчатый график с данными по времени называет каждый столбец
    по году, а таблица диапазона показывает нули. Поэтому эти три
    типа берут одно значение на серию и читают его как таблицу."""
    for panel in panels(built.DASHBOARD):
        if panel["type"] not in ("barchart", "stat", "table"):
            continue
        for target in panel["targets"]:
            assert target["instant"] is True, panel["title"]
            assert target["range"] is False, panel["title"]
            if panel["type"] in ("barchart", "table"):
                assert target["format"] == "table", panel["title"]


def test_panels_sit_inside_the_grid_and_do_not_cover_one_another(built: ModuleType) -> None:
    for panel in panels(built.DASHBOARD):
        place = panel["gridPos"]
        assert place["x"] >= 0 and place["x"] + place["w"] <= 24, panel["title"]

    placed = panels(built.DASHBOARD)
    for first in placed:
        for second in placed:
            if first is second:
                continue
            a, b = first["gridPos"], second["gridPos"]
            across = a["x"] < b["x"] + b["w"] and b["x"] < a["x"] + a["w"]
            down = a["y"] < b["y"] + b["h"] and b["y"] < a["y"] + a["h"]
            assert not (across and down), (first["title"], second["title"])


def test_every_value_of_the_counters_has_words_of_its_own_on_the_dashboard(
    built: ModuleType,
) -> None:
    """Значение, которое могут принять счётчики, а
    дашборд назвать не может, показывалось бы как есть."""
    assert set(built.INTENTS) == set(INTENTS)
    assert set(built.OUTCOMES) == set(OUTCOMES)
    assert set(built.REASONS) == set(REASONS)


def test_the_cost_panels_read_roubles_through_the_rate_the_application_gives(
    built: ModuleType,
) -> None:
    """Запрос курса без меток не умножает ничего, что несёт `intent`, и такая панель
    остаётся пустой. Панель с долларовой единицей показывает рубли как доллары."""
    costs = [
        panel
        for panel in panels(built.DASHBOARD)
        if panel["targets"] and "support_turn_cost_usd_total" in panel["targets"][0]["expr"]
    ]

    assert len(costs) == 2
    for panel in costs:
        assert panel["fieldConfig"]["defaults"]["unit"] == "currencyRUB", panel["title"]
        assert built.RUB_PER_USD in panel["targets"][0]["expr"], panel["title"]
        assert "в долларах" not in panel["description"], panel["title"]
    by_intent = next(panel for panel in costs if panel["type"] == "timeseries")
    assert f"* on() group_left() {built.RUB_PER_USD}" in by_intent["targets"][0]["expr"]
    # Курс по последнему значению за сутки: перезапущенное
    # приложение не должно обнулять стоимость ходов до него.
    assert built.RUB_PER_USD.startswith("max(last_over_time(support_rub_per_usd[")


def test_the_links_go_where_the_services_listen(built: ModuleType) -> None:
    urls = {link["url"] for link in built.DASHBOARD["links"]}

    assert "http://localhost:6006" in urls
    assert "http://localhost:8000/admin" in urls
