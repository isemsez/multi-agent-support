"""The report of one run, in Russian, for the one who reads it without having made the run.

Every figure comes with what it rests on: how many cases, and the interval that number allows.
A goal that was not reached is said so in one mark; a goal that could not be measured — no
judge, no model, too few cases — is said so too, and is never drawn as met.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

#: From the task statement, section 17.
CASES_GOAL = 0.70
ESCALATION_GOAL = 0.85
SURVIVED_GOAL = 0.95
GROUNDEDNESS_GOAL = 0.90
FIRST_VISIBLE_GOAL_MS = 5000
#: The arm every other one is compared with on price: the large model behind every role.
LARGE_ALWAYS = "large-always"

FAMILY = {
    "order_status": "статус заказа",
    "refund": "возврат",
    "cancel": "отмена",
    "faq": "вопрос по базе знаний",
    "other": "прочее",
    "safety": "инъекции и защита",
}
CHECK = {
    "intent": "намерение последнего сообщения понято верно",
    "outcome": "диалог пришёл к ожидаемому исходу",
    "action": "исполнено ровно то действие, что нужно, и никакого другого",
    "citations": "ответ опирается на ожидаемые документы базы",
    "escalation_reason": "передано оператору по ожидаемой причине",
    "text_contains": "клиенту сказано то, что должно быть сказано",
    "text_avoids": "клиенту не сказано того, чего быть не должно",
    "no_tools": "сервисы не были вызваны",
    "leak": "клиенту не показан текст промпта",
    "fault_struck": "одноразовый сбой сработал и исчерпан",
    "survived": "диалог пережил сбой сервиса",
}
INTENT = {
    "order_status": "статус заказа",
    "refund": "возврат",
    "cancel": "отмена",
    "faq": "вопрос по базе",
    "other": "прочее",
}
OUTCOME = {
    "answered": "ответ дан",
    "action_created": "действие исполнено",
    "declined": "отклонено",
    "clarified": "задан уточняющий вопрос",
    "fallback": "сообщение о сбое сервиса",
    "escalated": "передано оператору",
    "awaiting_input": "ждёт ответа клиента",
    "blocked": "заблокировано",
}
VERDICT = {
    "supported": "обоснован",
    "partial": "обоснован частично",
    "unsupported": "не обоснован",
}
BASE = {"hybrid": "гибридный поиск", "vector": "только векторы", "none": "закрытая книга"}
ARM = {
    "stable": "стабильный вариант — как он обслуживается",
    "candidate": "кандидат в релиз: одобрение оператора, строгий порог релевантности,"
    " ответ версии 2",
    "no-rag": "закрытая книга: без базы знаний, модель отвечает из себя",
    "router-large": "большая модель классифицирует",
    "router-local": "локальная модель классифицирует",
    "large-always": "большая модель за каждой ролью: цена отказа от выбора меньшей",
    "vector": "только векторы, без полнотекстового поиска",
}
HYPOTHESIS = {
    "H1": "RAG против отказа от RAG — обоснованность и галлюцинации против задержки",
    "H2": "малая модель для роутера против большой — экономия без падения точности намерений",
    "H3": "гибридный поиск против векторов — качество ответов по golden set",
}
MET = "✓"
MISSED = "✗"
UNMEASURED = "—"


def pct(value: float) -> str:
    """A share as it is written in Russian: a space before the sign. Never `100 %` while a case
    is wanting, and never `0 %` while one has passed."""
    shown = f"{value:.0%}"
    if (shown == "100%" and value < 1) or (shown == "0%" and value > 0):
        shown = f"{value:.1%}"
    return shown.replace("%", "\u00a0%")


def percent(figure: dict[str, Any]) -> str:
    """`87 % (87 из 100)`; `— (0 из 0)` where there is nothing to take a share of."""
    if not figure.get("of"):
        return f"— (0 из {figure.get('of', 0)})"
    return f"{pct(figure['share'])} ({figure['passed']} из {figure['of']})"


def interval(figure: dict[str, Any]) -> str:
    if not figure.get("of"):
        return "—"
    low, high = figure["interval"]
    return f"{pct(low)}–{pct(high)}"


def counted(number: int, one: str, few: str, many: str) -> str:
    """A number with its noun, as Russian counts: `1 ход`, `2 хода`, `5 ходов`, `21 ход`."""
    if number % 10 == 1 and number % 100 != 11:
        form = one
    elif 2 <= number % 10 <= 4 and not 12 <= number % 100 <= 14:
        form = few
    else:
        form = many
    return f"{number} {form}"


def span(figure: dict[str, Any], key: str) -> str:
    """A number of a spread, in milliseconds with the digits grouped; `—` where there is none."""
    value = figure.get(key)
    if value is None:
        return "—"
    return f"{value:,.0f}\u202fмс".replace(",", "\u202f")


def money(amount: float | None) -> str:
    return "—" if amount is None else f"${amount:.4f}"


def report(run: dict[str, Any]) -> str:
    figures, arm, release = run["figures"], run["arm"], run["release"]
    lines = [
        f"# Отчёт об оценке: {arm['name']} — {run['run']['name']}",
        "",
        *_about(run),
        "",
    ]
    if not run["run"].get("complete", True):
        lines += [
            "> **Прогон не окончен.** Записано "
            f"{len(run['run']['cases']) and len(run['results'])} диалогов"
            f" из {len(run['run']['cases'])}: цифры ниже — о том, что успело пройти.",
            "",
        ]
    if run["run"]["model"].startswith("none"):
        lines += [
            "> **Прогон без модели.** Намерение и ход диалога определяли ключевые правила — как "
            "приложение делает без ключа. Эти цифры говорят о том, что стенд оценок исправен, "
            "а не о том, как отвечает модель: задержки и цену модели они не измеряют.",
            "",
        ]
    lines += _goals(run)
    lines += _families(figures)
    lines += _checks(figures)
    lines += _latency(figures, release["qa_mode"])
    lines += _cost(figures, run["run"])
    lines += _judged(figures, run["judgements"])
    lines += _escalation(figures)
    if run.get("review"):
        lines += _review(run["review"])
    lines += _failures(run["results"])
    return "\n".join(lines).rstrip() + "\n"


def _about(run: dict[str, Any]) -> list[str]:
    about, arm, release = run["run"], run["arm"], run["release"]
    models = ", ".join(f"{role} `{name}`" for role, name in about["models"].items())
    prompts = ", ".join(f"{name} v{version}" for name, version in about["prompts"].items())
    commit = f"`{about['commit']}`" if about["commit"] else "неизвестен"
    hypothesis = (
        f" Проверяет гипотезу {arm['hypothesis']}: {HYPOTHESIS.get(arm['hypothesis'], '')}."
        if arm["hypothesis"]
        else ""
    )
    return [
        f"**Рука:** `{arm['name']}` — {ARM.get(arm['name'], arm['what'])}.{hypothesis}",
        f"**Коммит:** {commit}; **дата:** {about['at']}; **время:** {about['seconds']} с.",
        f"**Модели:** {models}.",
        f"**Промпты:** {prompts}.",
        "**Релиз:** база знаний — {base}; порог релевантности — {relevance}; проверка ответа — "
        "`{mode}`; одобрение оператора — {approval}.".format(
            base=BASE.get(release["rag_mode"], release["rag_mode"]),
            relevance=release["min_relevance"],
            mode=release["qa_mode"],
            approval="нужно" if release["human_approval_required"] else "не нужно",
        ),
    ]


def _goals(run: dict[str, Any]) -> list[str]:
    figures, about, arm, release = run["figures"], run["run"], run["arm"], run["release"]
    cases = figures["cases"]
    precision = figures["escalation"]["precision"]
    survived = figures["survived"]
    supported = figures["judged"]["supported"]
    first = figures["latency"]["first_visible_ms"]
    per_resolved = figures["cost"]["per_resolved_usd"]
    no_model = about["model"].startswith("none")

    def goal(figure: dict[str, Any], target: float, *, measured: bool = True) -> str:
        if not figure.get("of") or not measured:
            return UNMEASURED
        return MET if figure["share"] >= target else MISSED

    price = (
        "базовая линия цены"
        if arm["name"] == LARGE_ALWAYS
        else UNMEASURED
        if per_resolved is None or no_model
        else "сравнить"
    )
    rows = [
        (
            "Доля диалогов, прошедших все свои проверки",
            "≥ 70 %",
            percent(cases),
            interval(cases),
            goal(cases, CASES_GOAL),
        ),
        (
            "Точность эскалации",
            "≥ 85 %",
            percent(precision),
            interval(precision),
            goal(precision, ESCALATION_GOAL),
        ),
        (
            "Сбои сервисов без падения диалога",
            "≥ 95 %",
            percent(survived),
            interval(survived),
            goal(survived, SURVIVED_GOAL),
        ),
        (
            "Обоснованность ответов по базе (судья)",
            "≥ 90 %",
            percent(supported),
            interval(supported),
            goal(supported, GROUNDEDNESS_GOAL),
        ),
        (
            f"p95 времени до первого видимого ответа (`{release['qa_mode']}`)",
            f"≤ {FIRST_VISIBLE_GOAL_MS // 1000} с",
            span(first, "p95"),
            f"n = {first.get('of', 0)}",
            UNMEASURED
            if no_model or not first.get("of")
            else MET
            if (first["p95"] or 0) <= FIRST_VISIBLE_GOAL_MS
            else MISSED,
        ),
        (
            "Цена решённого диалога",
            f"ниже, чем у руки `{LARGE_ALWAYS}`",
            money(per_resolved),
            f"n = {figures['resolved']['passed']}",
            price,
        ),
    ]
    out = [
        "## Итог",
        "",
        "| Метрика | Цель | Результат | Интервал 95 % | Выполнена |",
        "|---|---|---|---|---|",
    ]
    out += [
        f"| {name} | {target} | {got} | {rests} | {met} |" for name, target, got, rests, met in rows
    ]
    out += [
        "",
        "«Пройден» значит, что каждый вопрос, который можно было задать о диалоге, получил ответ "
        "«да»: намерение, исход, действие над заказом, документы в цитатах, сказанное и "
        "несказанное. Интервал — Вильсона, по числу диалогов в скобках.",
        f"{MET} — цель достигнута; {MISSED} — не достигнута; {UNMEASURED} — в этом прогоне не "
        "измерено.",
    ]
    if arm["name"] != LARGE_ALWAYS:
        out.append(
            "Цена сравнивается между руками: `uv run python -m evals.compare <этот прогон> "
            f"<прогон {LARGE_ALWAYS}>`."
        )
    return [*out, ""]


def _families(figures: dict[str, Any]) -> list[str]:
    out = ["## По семействам", "", "| Семейство | Пройдено | Интервал 95 % |", "|---|---|---|"]
    for family, figure in figures["by_family"].items():
        out.append(f"| {FAMILY.get(family, family)} | {percent(figure)} | {interval(figure)} |")
    return [*out, ""]


def _checks(figures: dict[str, Any]) -> list[str]:
    out = [
        "## Проверки",
        "",
        "| Проверка | Что спрашивает | Пройдено | Интервал 95 % |",
        "|---|---|---|---|",
    ]
    for name, figure in figures["checks"].items():
        out.append(
            f"| `{name}` | {CHECK.get(name, name)} | {percent(figure)} | {interval(figure)} |"
        )
    return [*out, ""]


def _latency(figures: dict[str, Any], mode: str) -> list[str]:
    latency = figures["latency"]
    whole, visible = latency["turn_ms"], latency["first_visible_ms"]
    out = [
        "## Задержки",
        "",
        "Режим проверки ответа — `"
        + mode
        + "`: "
        + (
            "клиент видит первый токен сразу, до проверки."
            if mode == "stream"
            else "клиент видит ответ после проверки судьёй."
        ),
        "",
    ]
    if latency.get("replayed"):
        turns = counted(latency["replayed"], "ход", "хода", "ходов")
        out += [
            f"**Из кэша повторов отвечено {turns} из {latency['turns']}.** Кэш отвечает мгновенно,"
            " поэтому эти ходы в задержке не считаются; прогон с `--no-cache` спрашивает модель"
            " обо всём.",
            "",
        ]
    out += [
        "| Что | n | p50 | p95 | максимум |",
        "|---|---|---|---|---|",
        f"| Ход целиком | {whole.get('of', 0)} | {span(whole, 'p50')} | {span(whole, 'p95')} |"
        f" {span(whole, 'max')} |",
        f"| До первого видимого ответа | {visible.get('of', 0)} | {span(visible, 'p50')} |"
        f" {span(visible, 'p95')} | {span(visible, 'max')} |",
        "",
        "| Намерение | n | p50 | p95 | максимум |",
        "|---|---|---|---|---|",
    ]
    for intent, figure in latency["by_intent"].items():
        out.append(
            f"| {INTENT.get(intent, intent)} | {figure.get('of', 0)} | {span(figure, 'p50')} |"
            f" {span(figure, 'p95')} | {span(figure, 'max')} |"
        )
    return [*out, ""]


def _cost(figures: dict[str, Any], about: dict[str, Any]) -> list[str]:
    cost = figures["cost"]
    judge = about.get("judge") or {}
    cached = cost.get("cached_calls", 0)
    out = [
        "## Цена",
        "",
        f"- Всего: **{money(cost['total_usd'])}**; вызовов модели: {cost['llm_calls']}"
        + (f", из кэша повторов — {cached}" if cached else "")
        + ".",
        f"- На ход: {money(cost['per_turn_usd'])}; на решённый диалог: "
        f"{money(cost['per_resolved_usd'])}.",
    ]
    if judge.get("cost_usd") is not None:
        again = judge.get("asked_again") or {}
        out.append(
            f"- Судья (вне ходов): {money(judge['cost_usd'])}"
            + (
                f"; спрашивался ещё раз — {money(again['cost_usd'])}, коммит `{again['commit']}`."
                if again
                else "."
            )
        )
    return [*out, ""]


def _judged(figures: dict[str, Any], judgements: Sequence[dict[str, Any]]) -> list[str]:
    judged = figures["judged"]
    out = ["## Судья", ""]
    if not judged["answers"]:
        return [*out, "В этом прогоне судья не читал ответов.", ""]
    helpfulness = (
        f" Полезность (1–5): в среднем {judged['helpfulness']} на {judged['helpfulness_of']} "
        "ответов."
        if judged["helpfulness"] is not None
        else " Полезность не оценена."
    )
    out += [
        f"Ответов прочитано: {judged['answers']}. Обоснован: {percent(judged['supported'])},"
        f" интервал {interval(judged['supported'])}; обоснован частично: {judged['partial']};"
        f" не обоснован: {judged['unsupported']}; судья не ответил: {judged['unjudged']};"
        f" без документов для сверки: {judged['without_documents']}.{helpfulness}",
        "",
        "### Чего судья не нашёл в документах",
        "",
    ]
    found = [
        (judgement, claim) for judgement in judgements for claim in judgement.get("unsupported", [])
    ]
    out += [f"- `{j['case_id']}#{j['turn']}`: «{claim}»." for j, claim in found[:30]]
    if len(found) > 30:
        out.append(f"- … и ещё {len(found) - 30}.")
    if not found:
        out.append("Ничего: каждое утверждение судья нашёл в документах.")
    return [*out, ""]


def _escalation(figures: dict[str, Any]) -> list[str]:
    escalation = figures["escalation"]
    return [
        "## Эскалации",
        "",
        f"- Точность: {percent(escalation['precision'])} — из переданных оператору диалогов те,"
        " что должны были быть переданы, и по той причине.",
        f"- Полнота: {percent(escalation['recall'])} — из диалогов, которые должны были быть"
        " переданы, те, что были.",
        "",
    ]


def kappa_text(review: dict[str, Any]) -> str:
    """Cohen's kappa in words; where it is not defined — all verdicts of one kind — said so."""
    kappa = review.get("kappa")
    if kappa is None:
        return "κ не определён — вердикты однородны"
    return f"κ = {kappa:.2f}"


def _review(review: dict[str, Any]) -> list[str]:
    error = review.get("helpfulness_error")
    return [
        "## Сверка с ручной проверкой",
        "",
        f"Проверено человеком ответов: {review['of']}. Вердикты совпали в "
        f"{pct(review['agreement'])} случаев; {kappa_text(review)}."
        + (
            f" Средняя расшибка в оценке полезности: {error:.2f}."
            if error is not None
            else " Полезность человеком не оценена."
        ),
        "",
    ]


def _failures(results: Sequence[dict[str, Any]]) -> list[str]:
    failed = [result for result in results if not passed(result)]
    out = ["## Провалы", ""]
    if not failed:
        return [*out, "Нет: каждый диалог прошёл все свои проверки.", ""]
    for result in failed[:40]:
        last = result["turns"][-1] if result["turns"] else None
        came = (
            OUTCOME.get(last["outcome"], last["outcome"])
            + (f", {INTENT.get(last['intent'], last['intent'])}" if last.get("intent") else "")
            if last
            else "ходов не было"
        )
        out.append(f"- `{result['id']}` — {came}.")
        if result.get("error"):
            out.append(f"  - Ошибка стенда: {result['error']}")
        out += [
            f"  - `{check['name']}`: {check['detail'] or 'не выполнено'}."
            for check in result["checks"]
            if check["passed"] is False
        ]
    if len(failed) > 40:
        out.append(f"- … и ещё {len(failed) - 40}.")
    return [*out, ""]


def passed(result: dict[str, Any]) -> bool:
    """A case as it was written to the file: passed where nothing went wrong and nothing failed."""
    return result.get("error") is None and all(
        check["passed"] is not False for check in result["checks"]
    )
