"""Reads the prices of the models in use from the router into config/pricing.yaml.

The router bills in roubles and lists its prices per token in a public model list. The catalogue
keeps them in dollars per million tokens at the rate of the Central Bank of the day, and says
when and at what rate it was read. Run it when the price list or the rate moves:

    uv run python scripts/sync_pricing.py             the rate of the Central Bank
    uv run python scripts/sync_pricing.py --rate 80   offline, or at a rate of one's own
    uv run python scripts/sync_pricing.py --check     only say what has moved, change nothing
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml

from app.config import Settings

CATALOG = Path(__file__).resolve().parents[1] / "config" / "pricing.yaml"
CBR_DAILY = "https://www.cbr.ru/scripts/XML_daily.asp?date_req={day:02d}/{month:02d}/{year}"
#: How the Central Bank names the dollar.
DOLLAR = "R01235"
TIMEOUT = 30

#: A field of the catalogue, and the field of the router's price it is read from.
FIELDS = {
    "input_cache_hit": "input_cache_read",
    "input_cache_miss": "prompt",
    "output": "completion",
}
#: How far a price may lie from the catalogue's before `--check` calls it moved, as a share.
TOLERANCE = 0.01

Price = Mapping[str, float]

HEADER = """\
# USD per million tokens: the conservative choice for budgets.
#
# The models in use come through the router, which bills in roubles and lists its prices per
# token. Below they are at the rate of the Central Bank of the day of reading, which `source`
# names. Read them again when the price list or the rate moves:
#
#     uv run python scripts/sync_pricing.py
#
# A model missing from `models` is priced as `default`: never cheaper than any of them.
"""


def fetch(url: str, encoding: str = "utf-8") -> str:
    """The site of the Central Bank answers 404 to a client without a name, and writes in
    windows-1251; the router answers in UTF-8."""
    request = urllib.request.Request(url, headers={"User-Agent": "support-bot-pricing"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read().decode(encoding)


def router_prices(base_url: str) -> dict[str, dict[str, float]]:
    """The id and the price per token of every model the router lists."""
    listed = json.loads(fetch(f"{base_url.rstrip('/')}/models"))["data"]
    return {model["id"]: dict(model.get("pricing") or {}) for model in listed}


def central_bank_rate(day: date) -> float:
    """Roubles for a dollar, as the Central Bank set them for `day`."""
    xml = fetch(CBR_DAILY.format(day=day.day, month=day.month, year=day.year), "windows-1251")
    found = re.search(rf'<Valute ID="{DOLLAR}">.*?<Value>([\d,]+)</Value>', xml, re.DOTALL)
    if found is None:
        raise SystemExit(f"no price of the dollar for {day.isoformat()} at the Central Bank")
    return float(found.group(1).replace(",", "."))


def to_dollars(price: Price, rate: float) -> dict[str, float]:
    """Roubles per token into dollars per million tokens. A price with no field for a cache
    hit costs the same for a hit as for a miss."""
    dollars = {
        field: price[source] * 1_000_000 / rate
        for field, source in FIELDS.items()
        if source in price
    }
    dollars.setdefault("input_cache_hit", dollars["input_cache_miss"])
    return {field: round(value, 6) for field, value in dollars.items()}


def dearest(models: Mapping[str, Price]) -> dict[str, float]:
    """Never cheaper than any model, in every field: what a model missing from the list costs."""
    return {field: max(price[field] for price in models.values()) for field in FIELDS}


def render(source: Mapping[str, Any], models: Mapping[str, Price]) -> str:
    lines = [HEADER.rstrip("\n"), "source:"]
    lines += [f"  {key}: {json.dumps(value, ensure_ascii=False)}" for key, value in source.items()]
    lines.append("models:")
    for name, price in models.items():
        lines.append(f"  {json.dumps(name, ensure_ascii=False)}:")
        lines += [f"    {field}: {price[field]}" for field in FIELDS]
    lines.append("default:")
    lines += [f"  {field}: {value}" for field, value in dearest(models).items()]
    return "\n".join(lines) + "\n"


def report(catalog: Mapping[str, Any], fresh: Mapping[str, Price]) -> int:
    """What differs from the catalogue, a line each; 1 when anything does."""
    known = catalog["models"]
    moved = [
        f"{name}: {field} {known[name][field]} -> {price[field]}"
        for name, price in fresh.items()
        if name in known
        for field in FIELDS
        if abs(known[name][field] - price[field]) > TOLERANCE * price[field]
    ]
    for line in moved:
        print(line)
    gone = [name for name in known if name not in fresh]
    print(f"read on {catalog['source']['read_on']}: {len(moved)} prices have moved")
    return 1 if moved or gone else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read the prices of the router into the catalogue")
    parser.add_argument(
        "--rate", type=float, help="roubles for a dollar; default: the Central Bank"
    )
    parser.add_argument("--check", action="store_true", help="say what moved, change nothing")
    args = parser.parse_args(argv)

    settings = Settings()
    wanted = [name for name in (settings.model_small, settings.model_large) if name]
    listed = router_prices(settings.llm_base_url)
    missing = [name for name in wanted if name not in listed]
    if missing:
        raise SystemExit(f"the router does not list: {', '.join(missing)}")

    now = datetime.now(UTC)
    rate = args.rate if args.rate is not None else central_bank_rate(now.date())
    fresh = {name: to_dollars(listed[name], rate) for name in wanted}
    if args.check:
        return report(yaml.safe_load(CATALOG.read_text(encoding="utf-8")), fresh)

    source = {
        "router": settings.llm_base_url,
        "read_on": now.strftime("%Y-%m-%d %H:%M UTC"),
        "rub_per_usd": rate,
    }
    CATALOG.write_text(render(source, fresh), encoding="utf-8", newline="\n")
    for name, price in fresh.items():
        print(f"{name}: {price['input_cache_miss']} in, {price['output']} out, per million tokens")
    print(f"{CATALOG}: read at {rate} RUB for a dollar")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
