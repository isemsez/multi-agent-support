"""Builds infra/grafana/dashboards/support-bot-overview.json: «Support bot — overview».

Run once when the dashboard changes:  uv run python scripts/build_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUTPUT = Path(__file__).resolve().parents[1] / "infra" / "grafana" / "dashboards"
SOURCE = {"type": "prometheus", "uid": "prometheus"}

INTENTS = {
    "order_status": "статус заказа",
    "refund": "возврат",
    "cancel": "отмена",
    "faq": "вопрос по правилам",
    "other": "не распознано",
    "unknown": "неизвестно",
}
OUTCOMES = {
    "answered": "ответ дан",
    "action_created": "действие выполнено",
    "awaiting_input": "ждёт ответа клиента",
    "clarified": "уточняющий вопрос",
    "declined": "клиент отказался",
    "escalated": "передано оператору",
    "blocked": "заблокировано",
    "fallback": "сбой хода",
}
#: The same words the operator reads in the console for the same reason.
REASONS = {
    "USER_REQUESTED": "клиент попросил человека",
    "UNCLEAR_REQUEST": "запрос не распознан дважды",
    "NO_RELEVANT_POLICY": "в базе знаний нет ответа",
    "UNGROUNDED_ANSWER": "ответ не подтверждён базой",
    "GUARDRAIL": "сработала защита",
    "TOOL_FAILURE": "сервис недоступен",
    "OUTCOME_UNKNOWN": "результат действия неизвестен",
}
PALETTE = [
    "#705da0",
    "#629e51",
    "#eab839",
    "#584477",
    "#ba43a9",
    "#447ebc",
    "#ca6e29",
    "#15b4b4",
]


def mapping(table: dict[str, str], colored: bool = False) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for index, (value, text) in enumerate(table.items()):
        option: dict[str, Any] = {"text": text}
        if colored:
            option["color"] = PALETTE[index % len(PALETTE)]
        options[value] = option
    return {"type": "value", "options": options}


def query(
    expr: str,
    legend: str = "{{job}}",
    ref: str = "A",
    *,
    instant: bool = False,
    table: bool = False,
) -> dict[str, Any]:
    """Over time, or `instant`: one value per series, as a bar, a number or a table row is.

    `table` reads the labels as columns instead of packing them into the name of a series.
    """
    return {
        "refId": ref,
        "datasource": SOURCE,
        "editorMode": "code",
        "expr": expr,
        "legendFormat": legend,
        "range": not instant,
        "instant": instant,
        "format": "table" if table else "time_series",
    }


def panel(
    kind: str,
    title: str,
    targets: list[dict[str, Any]],
    grid: tuple[int, int, int, int],
    *,
    defaults: dict[str, Any] | None = None,
    overrides: list[dict[str, Any]] | None = None,
    options: dict[str, Any] | None = None,
    transformations: list[dict[str, Any]] | None = None,
    description: str = "",
) -> dict[str, Any]:
    width, height, x, y = grid
    return {
        "id": _next_id(),
        "type": kind,
        "title": title,
        "description": description,
        "datasource": SOURCE,
        "gridPos": {"w": width, "h": height, "x": x, "y": y},
        "fieldConfig": {"defaults": defaults or {}, "overrides": overrides or []},
        "options": options or {},
        "targets": targets,
        "transformations": transformations or [],
    }


_ids = iter(range(2, 200))


def _next_id() -> int:
    return next(_ids)


def row(title: str, y: int) -> dict[str, Any]:
    return {
        "id": _next_id(),
        "type": "row",
        "title": title,
        "collapsed": False,
        "gridPos": {"w": 24, "h": 1, "x": 0, "y": y},
        "panels": [],
    }


def stat(
    title: str,
    expr: str,
    unit: str,
    grid: tuple[int, int, int, int],
    *,
    description: str = "",
    **extra: Any,
) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "unit": unit,
        "decimals": extra.pop("decimals", 2),
        # Nothing to read a share of: a dash says so, where a number is expected.
        "noValue": "—",
        "thresholds": {"mode": "absolute", "steps": [{"color": "text", "value": None}]},
    }
    defaults.update(extra.pop("field", {}))
    return panel(
        "stat",
        title,
        [query(expr, instant=True)],
        grid,
        description=description,
        defaults=defaults,
        options={
            "colorMode": "value",
            "graphMode": "area",
            "justifyMode": "auto",
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
            "textMode": "auto",
            "orientation": "auto",
        },
        **extra,
    )


def series(
    title: str,
    queries: list[dict[str, Any]],
    grid: tuple[int, int, int, int],
    unit: str,
    **field: Any,
) -> dict[str, Any]:
    soft_max = field.pop("soft_max", None)
    defaults: dict[str, Any] = {
        "unit": unit,
        "custom": {
            "drawStyle": "line",
            "lineWidth": 1,
            "fillOpacity": 8,
            "showPoints": "never",
            "spanNulls": True,
            "pointSize": 4,
        },
    }
    if soft_max is not None:
        # The axis reads its soft limits under `custom`; on the field itself nothing reads them.
        defaults["custom"]["axisSoftMax"] = soft_max
    defaults.update(field)
    return panel(
        "timeseries",
        title,
        queries,
        grid,
        defaults=defaults,
        options={
            "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
            "tooltip": {"mode": "multi", "sort": "desc"},
        },
    )


def bars(
    title: str,
    expr: str,
    grid: tuple[int, int, int, int],
    labels: dict[str, str],
    *,
    by: str,
) -> dict[str, Any]:
    """A bar for each value of the label `by`.

    The query is read as a table, one row per value. Read as a time series, the chart takes the
    time of the value for its category, and every bar is called after the year.
    """
    return panel(
        "barchart",
        title,
        [query(expr, instant=True, table=True)],
        grid,
        defaults={
            "unit": "short",
            "decimals": 0,
            "min": 0,
            # Without a turn in the window the axis would reach a hundred for bars of zero.
            "custom": {"axisSoftMax": 1},
            "mappings": [mapping(labels, colored=True)],
        },
        options={
            "xField": by,
            "orientation": "horizontal",
            "showValue": "auto",
            "xTickLabelRotation": 0,
            "barWidth": 0.7,
            # The axis names the bars; a legend would say it once more.
            "legend": {"displayMode": "list", "placement": "bottom", "showLegend": False},
            "tooltip": {"mode": "single", "sort": "none"},
        },
    )


def quantile(q: float, stage: str, window: str, by: str = "") -> str:
    """Latency quantile of the turns; `by` splits it, as by variant."""
    group = f"by ({by + ', ' if by else ''}le)"
    return (
        f"histogram_quantile({q}, sum {group} "
        f'(rate(support_turn_latency_seconds_bucket{{stage="{stage}"}}[{window}])))'
    )


def ratio(part: str, whole: str, window: str) -> str:
    """The share of `part` in `whole` over the window, both read as totals."""
    return f"sum(increase({part}[{window}])) / sum(increase({whole}[{window}]))"


RANGE = "$__range"
RATE = "$__rate_interval"
#: The application says at what rate its price catalogue was read, in roubles for a dollar. The
#: cost counters stay in dollars; the cost panels read them in roubles through this. The last rate
#: said within a day: a series outlives its target by five minutes only, and an application that is
#: being restarted must not blank the cost of the turns before it.
RUB_PER_USD = "max(last_over_time(support_rub_per_usd[1d]))"

PANELS: list[dict[str, Any]] = []
Y = 0


def place(*panels: dict[str, Any]) -> None:
    global Y
    PANELS.extend(panels)
    Y = max(p["gridPos"]["y"] + p["gridPos"]["h"] for p in panels)


def line(y: int, x: int, width: int, height: int) -> tuple[int, int, int, int]:
    return (width, height, x, y)


place(
    panel(
        "text",
        "",
        [],
        line(Y, 0, 24, 4),
        options={
            "mode": "markdown",
            "content": (
                "# Support bot — overview\n"
                "Ходы бота поддержки за выбранный период: сколько их, чем они закончились, "
                "сколько стоили и где опирались на сбоившие сервисы. "
                "p95 хода — время, в которое уложились 95 ходов из 100; "
                "p50 ответа — половине ходов хватило меньшего времени до первого слова. "
                "Краски: зелёный — норма, жёлтый — внимание, красный — плохо."
            ),
        },
    )
)


# --- Шесть цифр: по одной за выбранный период ---
def ladder(*steps: tuple[str, float | None]) -> dict[str, Any]:
    """The colours of a number: each step is a colour and where it begins (`None` for always)."""
    return {
        "thresholds": {
            "mode": "absolute",
            "steps": [{"color": color, "value": value} for color, value in steps],
        }
    }


place(
    stat(
        "Ходы",
        f"sum(increase(support_turns_total[{RANGE}]))",
        "short",
        line(Y, 0, 4, 4),
        description="Сколько сообщений клиентов обработал бот за выбранный период.",
        decimals=0,
    ),
    stat(
        "Автономия",
        f"1 - {ratio('support_escalations_total', 'support_turns_total', RANGE)}",
        "percentunit",
        line(Y, 4, 4, 4),
        description="Доля ходов, которых хватило бота: не переданы оператору.",
        decimals=1,
        field=ladder(("red", None), ("yellow", 0.6), ("green", 0.8)),
    ),
    stat(
        "Стоимость",
        f"sum(increase(support_turn_cost_usd_total[{RANGE}])) * {RUB_PER_USD}",
        "currencyRUB",
        line(Y, 8, 4, 4),
        description=(
            "Стоимость вызовов моделей за период, в рублях: доллары счётчика "
            "по курсу, на котором прочитан каталог цен."
        ),
        decimals=2,
    ),
    stat(
        "p95 хода",
        quantile(0.95, "total", RANGE),
        "s",
        line(Y, 12, 4, 4),
        description="95 из 100 ходов уложились в это время от сообщения до ответа.",
        decimals=1,
    ),
    stat(
        "p50 ответа",
        quantile(0.5, "first_visible", RANGE),
        "s",
        line(Y, 16, 4, 4),
        description="Половине ходов хватило этого времени до первого видимого слова.",
        decimals=1,
    ),
    stat(
        "Сбои",
        ratio('support_tool_calls_total{status="error"}', "support_tool_calls_total", RANGE),
        "percentunit",
        line(Y, 20, 4, 4),
        description="Доля вызовов сервисов, которые не сработали. Отказ сервиса — не сбой.",
        decimals=1,
        field=ladder(("green", None), ("yellow", 0.02), ("red", 0.1)),
    ),
)

# --- Воронка ---
place(row("Воронка: ход → intent → результат", Y))
Y_ROW = Y
place(
    bars(
        "Ходы по intent",
        f"sum by (intent) (increase(support_turns_total[{RANGE}]))",
        line(Y_ROW, 0, 12, 8),
        INTENTS,
        by="intent",
    ),
    bars(
        "Результаты",
        f"sum by (outcome) (increase(support_turns_total[{RANGE}]))",
        line(Y_ROW, 12, 12, 8),
        OUTCOMES,
        by="outcome",
    ),
)

# --- Эскалации и сбои ---
place(row("Эскалации и сбои сервисов", Y))
Y_ROW = Y
place(
    bars(
        "Причины передачи оператору",
        f"sort_desc(sum by (reason) (increase(support_escalations_total[{RANGE}])))",
        # Wide enough for the longest reason to be read whole.
        line(Y_ROW, 0, 12, 8),
        REASONS,
        by="reason",
    ),
    panel(
        "table",
        "Что ответили сервисы",
        # `error`: the call did not work. `refused`: the service answered "no" to a request
        # it understood, as for an order that is not there.
        [
            # Only what did happen: the series exist at zero for every code there can be.
            query(
                "sum by (status, tool, error_code) "
                f'(increase(support_tool_calls_total{{status!="ok"}}[{RANGE}])) > 0',
                instant=True,
                table=True,
            )
        ],
        # Four columns read whole only in half the row.
        line(Y_ROW, 12, 12, 8),
        defaults={"unit": "short", "decimals": 0},
        overrides=[
            {
                # The name the column has after the table is organised below.
                "matcher": {"id": "byName", "options": "Итог"},
                "properties": [
                    {
                        "id": "mappings",
                        # A list of mappings, as on any other panel.
                        "value": [
                            {
                                "type": "value",
                                "options": {
                                    "refused": {"text": "отказ"},
                                    "error": {"text": "сбой", "color": "red"},
                                },
                            }
                        ],
                    }
                ],
            }
        ],
        options={"showHeader": True, "cellHeight": "sm"},
        transformations=[
            {
                "id": "organize",
                "options": {
                    "excludeByName": {"Time": True},
                    "indexByName": {"status": 0, "tool": 1, "error_code": 2, "Value": 3},
                    "renameByName": {
                        "status": "Итог",
                        "tool": "Инструмент",
                        "error_code": "Код",
                        "Value": "Вызовов",
                    },
                },
            }
        ],
    ),
)

# --- Задержки и стоимость ---
place(row("Задержки и стоимость", Y))
Y_ROW = Y
place(
    series(
        "Задержка хода: квантили",
        [
            query(quantile(0.5, "total", RATE), "p50, полный ход", "A"),
            query(quantile(0.95, "total", RATE), "p95, полный ход", "B"),
            query(quantile(0.5, "first_visible", RATE), "p50, до первого ответа", "C"),
            query(quantile(0.95, "first_visible", RATE), "p95, до первого ответа", "D"),
        ],
        line(Y_ROW, 0, 12, 8),
        "s",
        min=0,
    ),
    series(
        "Стоимость в минуту по intent",
        [
            query(
                f"sum by (intent) (rate(support_turn_cost_usd_total[{RATE}])) * 60 "
                # One rate for every series of the left side, whatever its intent.
                f"* on() group_left() {RUB_PER_USD}",
                "{{intent}}",
            )
        ],
        line(Y_ROW, 12, 6, 8),
        "currencyRUB",
        min=0,
        # Without a turn the axis reached a hundred roubles; a rouble a minute is the least
        # worth a tick.
        soft_max=1,
    ),
    bars(
        "Токены по модели",
        f"sum by (model) (increase(support_llm_tokens_total[{RANGE}]))",
        line(Y_ROW, 18, 6, 8),
        {},
        by="model",
    ),
)

# --- Варианты и shadow ---
place(row("Варианты и shadow", Y))
Y_ROW = Y
place(
    series(
        "Ходов в минуту по варианту",
        [query(f"sum by (variant) (rate(support_turns_total[{RATE}])) * 60", "{{variant}}")],
        line(Y_ROW, 0, 6, 7),
        "short",
        min=0,
        soft_max=1,
    ),
    series(
        "p95 хода по варианту",
        [query(quantile(0.95, "total", RATE, by="variant"), "{{variant}}")],
        line(Y_ROW, 6, 6, 7),
        "s",
        min=0,
    ),
    series(
        "Расхождения shadow, в минуту",
        [
            query(
                f"sum by (dimension) (rate(support_shadow_diff_total[{RATE}])) * 60",
                "{{dimension}}",
            )
        ],
        line(Y_ROW, 12, 6, 7),
        "short",
        min=0,
        soft_max=1,
    ),
    series(
        "Очередь shadow",
        [query("sum by (status) (support_shadow_queue_items)", "{{status}}")],
        line(Y_ROW, 18, 6, 7),
        "short",
        min=0,
        soft_max=2,
        mappings=[mapping({"queued": "ждёт прогона", "running": "прогоняется"})],
        description=(
            "Живые ходы, отданные воркеру shadow (`make shadow`). Растёт — воркер не успевает,"
            " остановлен или превысил свой бюджет на час."
        ),
    ),
)

# --- Сервисы ---
place(row("Сервисы, на которые опирается бот", Y))
Y_ROW = Y
place(
    series(
        "Запросов в секунду",
        [
            query(
                f"sum by (service, status) (rate(mock_requests_total[{RATE}]))",
                "{{service}} · {{status}}",
            )
        ],
        line(Y_ROW, 0, 9, 8),
        "reqps",
        min=0,
        soft_max=1,
    ),
    series(
        "p95 ответа сервиса",
        [
            query(
                "histogram_quantile(0.95, sum by (service, le) "
                f"(rate(mock_request_latency_seconds_bucket[{RATE}])))",
                "{{service}}",
            )
        ],
        line(Y_ROW, 9, 5, 8),
        "s",
        min=0,
    ),
    # A service answering "no" is not here: only calls that did not work.
    series(
        "Доля неудавшихся вызовов",
        [
            query(
                f'sum by (tool) (rate(support_tool_calls_total{{status="error"}}[{RATE}])) '
                f"/ sum by (tool) (rate(support_tool_calls_total[{RATE}]))",
                "{{tool}}",
            )
        ],
        line(Y_ROW, 14, 5, 8),
        "percentunit",
        max=1,
    ),
    series(
        "Инъекции сбоев",
        [
            query(
                f"sum by (service, mode) (increase(mock_chaos_hits_total[{RATE}]))",
                "{{service}} · {{mode}}",
            )
        ],
        line(Y_ROW, 19, 5, 8),
        "short",
        min=0,
    ),
)

DASHBOARD = {
    "uid": "support-bot-overview",
    "title": "Support bot — overview",
    "description": "Ходы бота поддержки: воронка, эскалации, задержки, стоимость и сервисы.",
    "tags": ["support-bot"],
    "timezone": "browser",
    "editable": True,
    "graphTooltip": 1,
    "refresh": "10s",
    "schemaVersion": 39,
    "version": 1,
    "time": {"from": "now-1h", "to": "now"},
    "templating": {"list": []},
    "annotations": {"list": []},
    "links": [
        {
            "title": "Phoenix: трейсы",
            "type": "link",
            "url": "http://localhost:6006",
            "targetBlank": True,
        },
        {
            "title": "Консоль оператора",
            "type": "link",
            "url": "http://localhost:8000/admin",
            "targetBlank": True,
        },
    ],
    "panels": PANELS,
}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "support-bot-overview.json"
    target.write_text(
        json.dumps(DASHBOARD, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"{target}: {len(PANELS)} panels")


if __name__ == "__main__":
    main()
