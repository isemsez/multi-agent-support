"""Reading the prices of the router into the catalogue: the sums, and the file it writes."""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml

from app.llm.pricing import Pricing
from app.llm.types import Usage

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "sync_pricing.py"

#: What the router listed for the two models on 2026-12-11, in roubles per token.
FLASH = {
    "prompt": 3.916756844e-06,
    "completion": 3.916756844e-05,
    "input_cache_read": 1.958378422e-07,
}
PRO = {
    "prompt": 8.272190454528e-05,
    "completion": 0.00024816571363584,
    "input_cache_read": 2.632060599168e-06,
}
#: Roubles for a dollar on that day.
RATE = 82.7717


@pytest.fixture(scope="module")
def sync() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sync_pricing", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_roubles_per_token_become_dollars_per_million(sync: ModuleType) -> None:
    price = sync.to_dollars(FLASH, RATE)

    assert price["input_cache_hit"] == pytest.approx(0.002366, abs=1e-6)
    assert price["input_cache_miss"] == pytest.approx(0.04732, abs=1e-5)
    assert price["output"] == pytest.approx(0.4732, abs=1e-4)
    # The same roubles are half the dollars at twice the rate.
    assert sync.to_dollars(FLASH, 2 * RATE)["output"] == pytest.approx(
        price["output"] / 2, abs=1e-5
    )


def test_a_price_without_a_cache_field_costs_the_same_for_a_hit(sync: ModuleType) -> None:
    price = sync.to_dollars({"prompt": 1e-6, "completion": 1e-5}, 100)

    assert price == {"input_cache_hit": 0.01, "input_cache_miss": 0.01, "output": 0.1}


def test_the_dearest_is_never_cheaper_than_any_model_in_any_field(sync: ModuleType) -> None:
    dearest = sync.dearest(
        {
            "wide": {"input_cache_hit": 1.0, "input_cache_miss": 10.0, "output": 100.0},
            "deep": {"input_cache_hit": 3.0, "input_cache_miss": 5.0, "output": 40.0},
        }
    )

    assert dearest == {"input_cache_hit": 3.0, "input_cache_miss": 10.0, "output": 100.0}


def test_the_written_catalogue_reads_back_and_the_application_reads_it(
    sync: ModuleType, tmp_path: Path
) -> None:
    models = {"~d/flash": sync.to_dollars(FLASH, RATE), "~d/pro": sync.to_dollars(PRO, RATE)}
    source = {
        "router": "https://router.example/v1",
        "read_on": "2026-12-11 14:46 UTC",
        "rub_per_usd": RATE,
    }

    text = sync.render(source, models)

    catalog: dict[str, Any] = yaml.safe_load(text)
    assert catalog["source"] == source
    assert catalog["models"] == models
    assert catalog["default"] == models["~d/pro"]
    target = tmp_path / "pricing.yaml"
    target.write_text(text, encoding="utf-8")
    usage = Usage(prompt_tokens=1_000_000, completion_tokens=0)
    pricing = Pricing.load(target)
    assert pricing.cost("~d/flash", usage) == pytest.approx(0.04732, abs=1e-5)
    # And back: a million prompt tokens in roubles are the router's own price again.
    assert pricing.to_rubles(pricing.cost("~d/flash", usage)) == pytest.approx(
        FLASH["prompt"] * 1_000_000, rel=1e-5
    )


def test_the_dollar_is_read_out_of_the_answer_of_the_bank(
    sync: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    answer = (
        '<?xml version="1.0" encoding="windows-1251"?>'
        '<ValCurs Date="11.12.2026"><Valute ID="R01235"><CharCode>USD</CharCode>'
        "<Nominal>1</Nominal><Value>82,7717</Value></Valute>"
        '<Valute ID="R01239"><CharCode>EUR</CharCode><Value>97,0152</Value></Valute></ValCurs>'
    )
    monkeypatch.setattr(sync, "fetch", lambda url, *args: asked.append(url) or answer)

    assert sync.central_bank_rate(date(2026, 12, 11)) == RATE
    assert asked == [sync.CBR_DAILY.format(day=11, month=12, year=2026)]


def test_check_says_what_moved(sync: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    catalog: dict[str, Any] = {
        "source": {"read_on": "2026-12-08 10:00 UTC"},
        "models": {
            "~d/flash": {"input_cache_hit": 0.00182, "input_cache_miss": 0.0364, "output": 0.364}
        },
    }
    fresh = {"~d/flash": sync.to_dollars(FLASH, RATE)}

    assert sync.report(catalog, fresh) == 1
    assert "~d/flash: input_cache_miss 0.0364 -> 0.04732" in capsys.readouterr().out

    unchanged = {
        "~d/flash": {key: value * 1.005 for key, value in catalog["models"]["~d/flash"].items()}
    }
    assert sync.report(catalog, unchanged) == 0


def test_the_command_writes_the_models_the_settings_name(
    sync: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The router lists hundreds of models: only the two in use belong to the catalogue."""
    target = tmp_path / "pricing.yaml"
    settings = SimpleNamespace(
        llm_base_url="https://router.example/v1/",
        model_small="~d/flash",
        model_large="~d/pro",
    )
    monkeypatch.setattr(sync, "CATALOG", target)
    monkeypatch.setattr(sync, "Settings", lambda: settings)
    monkeypatch.setattr(
        sync, "router_prices", lambda base: {"~d/flash": FLASH, "~d/pro": PRO, "other/x": {}}
    )
    monkeypatch.setattr(sync, "central_bank_rate", lambda day: RATE)

    assert sync.main([]) == 0

    catalog: dict[str, Any] = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert list(catalog["models"]) == ["~d/flash", "~d/pro"]
    assert catalog["default"] == catalog["models"]["~d/pro"]
    assert catalog["source"]["router"] == "https://router.example/v1/"


def test_a_model_the_router_does_not_list_stops_the_command(
    sync: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = SimpleNamespace(
        llm_base_url="https://router.example/v1", model_small="~gone/model", model_large=None
    )
    monkeypatch.setattr(sync, "Settings", lambda: settings)
    monkeypatch.setattr(sync, "router_prices", lambda base: {"~d/flash": FLASH})

    with pytest.raises(SystemExit, match="does not list: ~gone/model"):
        sync.main([])
