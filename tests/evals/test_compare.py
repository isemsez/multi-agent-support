"""Два прогона друг против друга по общим кейсам; выборка, которую проверяет человек."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from app.orchestrator.state import Release
from evals import compare, review
from evals.metrics import summarise
from evals.record import CaseResult, Judgement
from evals.report import counted, pct, report
from tests.evals.helpers import done, judged, six

NB = "\u00a0"
ROW = "| Доля диалогов, прошедших все свои проверки |"


def run(
    name: str,
    arm: str,
    results: list[CaseResult],
    judgements: list[Judgement] | None = None,
    **about: Any,
) -> dict[str, Any]:
    """Прогон в том виде, как стенд записывает его в свой файл."""
    asked = [asdict(judgement) for judgement in judgements or []]
    return {
        "run": {
            "name": name,
            "at": "2026-12-11T12:00:00+00:00",
            "commit": "abc1234",
            "seconds": 1.5,
            "model": "configured",
            "models": {"router": "small"},
            "prompts": {"router.classify": 1},
            "cases": [result.id for result in results],
            "complete": True,
            "judge": None,
            **about,
        },
        "arm": {"name": arm, "hypothesis": "H1" if arm == "no-rag" else None, "what": "moved"},
        "release": Release().model_dump(mode="json"),
        "figures": summarise(results, judgements or []),
        "results": [result.to_dict() for result in results],
        "judgements": asked,
    }


def test_only_the_cases_both_ran_are_compared() -> None:
    first = run("first", "stable", six())
    again = [*six()[1:4], six()[5]]
    again[2] = done("cancel-d", "cancel", "answered", ["escalated"])
    again[3] = done("faq-f", "faq", "answered", ["answered"], passed=False)
    second = run("second", "no-rag", again)

    compared = compare.compare(first, second)

    assert (compared["common"], compared["only_first"], compared["only_second"]) == (4, 2, 0)
    # По одним и тем же четырём кейсам: два из четырёх против двух из четырёх.
    cases = compared["cases"]
    assert (cases["first_of"], cases["second_of"], cases["first"], cases["second"]) == (
        4,
        4,
        0.5,
        0.5,
    )
    assert compared["flips"] == {"better": ["faq-f"], "worse": ["cancel-d"]}
    # Времена считаются так же, как у ходов, — в миллисекундах.
    turn = compared["latency"]["turn_ms"]
    assert (turn["first"], turn["first_p50"], turn["first_p95"]) == (100.0, 100.0, 100.0)
    assert compared["cost"]["difference"] is not None


def test_a_difference_chance_could_have_made_is_not_called_one() -> None:
    first = run("first", "stable", six())
    extra = [done(f"x-{n}", "faq", "answered", ["answered"]) for n in range(20)]
    second = run("second", "stable", [*extra, *six()[2:4]])

    compared = compare.compare(first, second)

    # Два кейса в обоих прогонах, провалены в обоих: интервал накрывает ноль, и текст так и говорит.
    assert compared["cases"]["difference"]["sure"] is False
    assert (
        f"{ROW} 0{NB}% (0 из 2) | 0{NB}% (0 из 2) | 0.0 п. п. | 0.0 п. п. … 0.0 п. п. | нет |"
        in compare.render(compared)
    )


def test_the_comparison_is_written_to_be_read() -> None:
    compared = compare.compare(run("first", "stable", six()), run("second", "no-rag", six()))
    text = compare.render(compared)

    assert text.startswith("# Сравнение: stable и no-rag\n")
    assert (
        "Первый прогон — `first`: стабильный вариант — как он обслуживается; коммит abc1234."
        in text
    )
    assert (
        "Второй прогон — `second`: закрытая книга: без базы знаний, модель отвечает из себя" in text
    )
    assert "Сравниваются общие диалоги: 6." in text
    for title in ("## Диалоги", "## Проверки", "## Задержки и цена", "## Судья"):
        assert title in text
    assert "## Цена решённого диалога" in text
    # Ничто не разошлось: раздела с перечнем нет.
    assert "Где прогоны разошлись" not in text
    # Ни в одном прогоне судья не проверил ни одного ответа.
    assert "| Обоснованность ответов | — | — | — | — | — |" in text


def test_turns_the_cache_answered_are_left_out_of_the_latency_and_said() -> None:
    """Кэш отвечает мгновенно: внутри него прогон выглядел бы быстрее своей модели."""
    replayed = six()
    for result in replayed[:5]:
        result.turns[0].cached_calls = 1
    replayed[5].turns[0].latency_ms = 900
    replayed[5].turns[0].ttfb_ms = 900

    compared = compare.compare(run("first", "stable", replayed), run("second", "no-rag", six()))
    text = compare.render(compared)

    turn = compared["latency"]["turn_ms"]
    assert (turn["first_of"], turn["first"], turn["second_of"]) == (1, 900.0, 6)
    assert (
        "Первый прогон — `first`: стабильный вариант — как он обслуживается; коммит abc1234"
        "; из кэша повторов — 5 ходов, их задержка не сравнивается." in text
    )
    # Второй прогон спрашивал модель обо всём: о кэше не сказано ничего.
    assert (
        "Второй прогон — `second`: закрытая книга: без базы знаний, модель отвечает из себя; "
        "коммит abc1234." in text
    )


def test_what_the_judge_said_is_compared_over_the_answers_both_judged() -> None:
    mine = [
        judged("faq-a", groundedness="supported", helpfulness=5),
        judged("faq-f", groundedness="supported", helpfulness=4),
    ]
    theirs = [
        judged("faq-a", groundedness="unsupported", helpfulness=3),
        judged("faq-g", groundedness="unsupported", helpfulness=1),
    ]
    compared = compare.compare(
        run("first", "stable", six(), mine), run("second", "no-rag", six(), theirs)
    )

    # `faq-g` не было в первом прогоне: общим для обоих остаётся только `faq-a`.
    grounded = compared["grounded"]
    assert (grounded["first"], grounded["first_of"], grounded["second"], grounded["second_of"]) == (
        1.0,
        2,
        0.0,
        1,
    )
    assert grounded["difference"]["difference"] == 1.0
    # 4.5 в первом против 3 во втором.
    assert compared["helpfulness"]["difference"]["difference"] == 1.5


def test_a_run_that_is_not_there_is_not_compared(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(FileNotFoundError, match="no run named 'nope'"):
        compare.load("nope", tmp_path)

    assert compare.main(["first", "nope", "--out", str(tmp_path)]) == 2
    assert "no run named 'first'" in capsys.readouterr().err


def test_the_comparison_is_written_next_to_the_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, arm in (("first", "stable"), ("second", "no-rag")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "results.json").write_text(
            json.dumps(run(name, arm, six()), ensure_ascii=False), encoding="utf-8"
        )

    assert compare.main(["first", "second", "--out", str(tmp_path)]) == 0

    written = (tmp_path / "first-vs-second.md").read_text(encoding="utf-8")
    assert written.startswith("# Сравнение: stable и no-rag")
    assert capsys.readouterr().out.startswith("# Сравнение: stable и no-rag")


# --- Отчёт одного прогона ---


def test_a_share_is_written_as_it_is_and_never_as_more_than_it_is() -> None:
    assert (pct(1.0), pct(0), pct(0.87)) == (f"100{NB}%", f"0{NB}%", f"87{NB}%")
    # После округления первый заявлял бы всё, а последний — ничего.
    assert (pct(0.996), pct(0.994), pct(0.004)) == (f"99.6{NB}%", f"99{NB}%", f"0.4{NB}%")


def test_a_number_comes_with_its_noun_as_russian_counts() -> None:
    forms = ("ход", "хода", "ходов")
    assert [counted(number, *forms) for number in (1, 2, 5, 11, 21, 22, 25)] == [
        "1 ход",
        "2 хода",
        "5 ходов",
        "11 ходов",
        "21 ход",
        "22 хода",
        "25 ходов",
    ]


def test_a_report_says_how_many_turns_the_cache_answered() -> None:
    """Перед цифрами, а не под ними: задержка читается по тому, что осталось от ходов."""
    replayed = six()
    replayed[0].turns[0].cached_calls = 1

    text = report(run("again", "stable", replayed))

    assert (
        "**Из кэша повторов отвечено 1 ход из 6.** Кэш отвечает мгновенно, поэтому эти ходы в "
        "задержке не считаются; прогон с `--no-cache` спрашивает модель обо всём.\n\n"
        "| Что | n | p50 | p95 | максимум |\n|---|---|---|---|---|\n| Ход целиком | 5 |" in text
    )
    assert "из кэша повторов — 1." in text
    assert "Из кэша повторов" not in report(run("live", "stable", six()))


def test_the_report_says_what_was_reached_what_was_not_and_what_was_not_measured() -> None:
    made = run("dry", "stable", six(), model="none (keyword rules)", commit=None)
    text = report(made)

    assert text.startswith("# Отчёт об оценке: stable — dry\n")
    assert "> **Прогон без модели.**" in text
    assert "**Коммит:** неизвестен;" in text
    goals = text[text.index("## Итог") : text.index("## По семействам")]
    # Четыре из шести — меньше семи десятых: сказано так, и сразу видно, на чём это основано.
    assert f"{ROW} ≥ 70 % | 67{NB}% (4 из 6) | 30{NB}%–90{NB}% | ✗ |" in goals
    # Без модели время до первого ответа не засчитывается модели и не оценивается.
    assert (
        "| p95 времени до первого видимого ответа (`strict`) | ≤ 5 с | 50\u202fмс | n = 6 | — |"
        in goals
    )
    assert "| Обоснованность ответов по базе (судья) | ≥ 90 % | — (0 из 0) | — | — |" in goals
    failures = text[text.index("## Провалы") :]
    assert "- `order_status-c` — передано оператору, статус заказа." in failures
    assert "- `cancel-d` — ответ дан, отмена." in failures
    assert "`outcome`: не выполнено." in failures
    # Прошедший диалог не входит в список провалов.
    assert "faq-a" not in failures


def test_a_report_says_when_the_judge_was_asked_again() -> None:
    again = {"commit": "abc1234", "cost_usd": 0.005}
    made = run(
        "live", "stable", six(), judge={"cost_usd": 0.02, "prompts": {}, "asked_again": again}
    )

    assert "- Судья (вне ходов): $0.0200; спрашивался ещё раз — $0.0050, коммит `abc1234`." in (
        report(made)
    )
    once = run("live", "stable", six(), judge={"cost_usd": 0.02, "prompts": {}})
    assert "- Судья (вне ходов): $0.0200." in report(once)


def test_a_report_of_an_unfinished_run_says_so() -> None:
    made = run("cut", "stable", six(), complete=False)
    made["run"]["cases"] = [*[result.id for result in six()], "refund-more"]
    assert "> **Прогон не окончен.** Записано 6 диалогов из 7" in report(made)


def test_a_report_tells_of_the_judge_and_of_a_hand_check() -> None:
    judgements = [
        judged(
            "faq-a",
            groundedness="unsupported",
            unsupported=["60 дней", "бесплатно"],
            helpfulness=2,
        ),
        judged("faq-f", groundedness="supported", helpfulness=5, comment="по делу"),
        judged("refund-b", unjudged="groundedness: judge unavailable"),
        Judgement(case_id="refund-e", turn=0, question="…", answer="…"),
    ]
    made = run("judged", "stable", six(), judgements)
    made["review"] = {"of": 2, "agreement": 0.5, "kappa": None, "helpfulness_error": 1.0}
    text = report(made)

    judge = text[text.index("## Судья") : text.index("## Эскалации")]
    assert f"Обоснован: 50{NB}% (1 из 2), интервал 9{NB}%–91{NB}%;" in judge
    assert "судья не ответил: 1; без документов для сверки: 1." in judge
    assert "Полезность (1–5): в среднем 3.5 на 2 ответов." in judge
    assert "- `faq-a#0`: «60 дней»." in judge
    assert "- `faq-a#0`: «бесплатно»." in judge
    checked = text[text.index("## Сверка с ручной проверкой") : text.index("## Провалы")]
    assert (
        f"Проверено человеком ответов: 2. Вердикты совпали в 50{NB}% случаев; κ не определён"
        in checked
    )
    assert "Средняя расшибка в оценке полезности: 1.00." in checked
    # Ни один кейс не спрашивал причину передачи оператору: вопроса нет в таблице.
    assert "`escalation_reason`" not in text


# --- Выборка, которую проверяет человек ---


def test_the_sample_holds_every_answer_the_judge_doubted_and_a_share_of_the_rest() -> None:
    judgements = [judged(f"faq-{n}", groundedness="supported") for n in range(30)]
    judgements += [
        judged("faq-x", groundedness="unsupported"),
        judged("faq-y", groundedness="partial"),
    ]

    chosen = review.sample(judgements, size=10)
    assert len(chosen) == 10
    assert {"faq-x", "faq-y"} <= {answer["case_id"] for answer in chosen}
    assert [answer["case_id"] for answer in chosen] == [
        answer["case_id"] for answer in review.sample(judgements, size=10)
    ]

    # Сомнений больше, чем вмещает выборка: в выборку попадают только сомнения.
    doubts = [
        judged("faq-x", groundedness="unsupported"),
        judged("faq-y", groundedness="partial"),
        judged("faq-z", groundedness="unsupported"),
    ]
    only_doubts = review.sample([*judgements[:5], *doubts], size=2)
    assert len(only_doubts) == 2
    assert all(answer["groundedness"] != "supported" for answer in only_doubts)


def test_the_sample_is_written_to_be_filled_in_and_read_back(tmp_path: Path) -> None:
    path = tmp_path / "sample.md"
    made = run(
        "r",
        "stable",
        six(),
        [
            judged(
                "faq-a",
                groundedness="unsupported",
                unsupported=["60 дней"],
                helpfulness=2,
                comment="выдумка",
            ),
            judged("faq-b", groundedness="supported", helpfulness=5),
        ],
    )
    assert review.write_sample(made, path) == 2
    written = path.read_text(encoding="utf-8")
    assert "| faq-a#0 |  |  |  |" in written and "| faq-b#0 |  |  |  |" in written
    assert "Судья: не обоснован; «60 дней»; полезность 2 — выдумка" in written
    # Пока ничего не заполнено: строки как были выписаны, так ничего и не говорят.
    assert review.read_sample(path) == {}

    filled = written.replace("| faq-a#0 |  |  |  |", "| faq-a#0 | supported | 3 | спорно |")
    filled = filled.replace("| faq-b#0 |  |  |  |", "| faq-b#0 | Непонятно | 9 | |")
    filled += "\n| faq-c#0 | partial | 4 | лишняя строка |\n| просто строка | 1 | 2 | 3 |\n"
    path.write_text(filled, encoding="utf-8")

    assert review.read_sample(path) == {
        "faq-a#0": {"groundedness": "supported", "helpfulness": 3, "note": "спорно"},
        # Слово не из вердиктов и оценка вне диапазона остаются без ответа.
        "faq-b#0": {"groundedness": "", "helpfulness": None, "note": ""},
        "faq-c#0": {"groundedness": "partial", "helpfulness": 4, "note": "лишняя строка"},
    }
    assert review.read_sample(tmp_path / "elsewhere.md") == {}


def test_agreement_with_a_person_is_counted_over_what_the_person_checked() -> None:
    said = [
        ("supported", 5),
        ("supported", 4),
        ("unsupported", 2),
        ("supported", 3),
        ("partial", 3),
    ]
    judgements = [judged(f"c{n}", groundedness=g, helpfulness=h) for n, (g, h) in enumerate(said)]
    # Ответ в таблице назван по кейсу и ходу.
    human = {
        f"c{n}#0": {"groundedness": g, "helpfulness": h, "note": ""}
        for n, (g, h) in enumerate(said)
    }
    # Человек считает третий ответ обоснованным и находит
    # первый менее полезным; до пятого дело не доходит.
    human["c2#0"]["groundedness"] = "supported"
    human["c0#0"]["helpfulness"] = 4
    del human["c4#0"]

    # При таких крайних даже случайность дала бы ту же долю: каппа равна нулю.
    assert review.agreement(judgements, human) == {
        "of": 4,
        "verdicts_of": 4,
        "agreement": 0.75,
        "kappa": 0.0,
        "helpfulness_error": 0.25,
        "scores_of": 4,
    }
    assert review.agreement(judgements, {})["of"] == 0


def test_kappa_is_agreement_beyond_chance_and_nothing_where_it_is_undefined() -> None:
    assert review._kappa([("a", "a"), ("a", "a"), ("b", "b"), ("b", "a")]) == 0.5
    # С обеих сторон все суждения одного рода: даже случайность дала бы то же согласие.
    assert review._kappa([("a", "a"), ("a", "a")]) is None
    assert review._kappa([]) is None
    # Согласны два из трёх, хотя чистая случайность дала бы четыре из девяти.
    assert review._kappa([("a", "a"), ("b", "b"), ("a", "b")]) == 0.4


def _written(tmp_path: Path, judgements: list[Judgement]) -> Path:
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "results.json").write_text(
        json.dumps(run("r", "stable", six(), judgements), ensure_ascii=False), encoding="utf-8"
    )
    return tmp_path / "r"


def test_a_filled_sample_is_read_into_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(review, "OUT", tmp_path)
    sample = tmp_path / "sample.md"
    directory = _written(tmp_path, [judged("faq-a", groundedness="supported", helpfulness=5)])

    # Сначала выборка выписывается — чтобы человек её заполнил.
    assert review.main(["r", "--sample", str(sample)]) == 0
    assert "1 answers in" in capsys.readouterr().out

    # Ничего не заполнено: читать обратно нечего.
    assert review.main(["r", "--read", "--sample", str(sample)]) == 1
    assert "nothing filled in" in capsys.readouterr().err
    assert not (directory / "review.json").exists()

    sample.write_text(
        sample.read_text(encoding="utf-8").replace(
            "| faq-a#0 |  |  |  |", "| faq-a#0 | supported | 4 | |"
        ),
        encoding="utf-8",
    )
    assert review.main(["r", "--read", "--sample", str(sample)]) == 0
    kept = json.loads((directory / "review.json").read_text(encoding="utf-8"))
    assert (kept["of"], kept["agreement"], kept["helpfulness_error"]) == (1, 1.0, 1.0)
    assert "## Сверка с ручной проверкой" in (directory / "report.md").read_text(encoding="utf-8")


def test_there_is_no_sample_from_a_run_whose_judge_read_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(review, "OUT", tmp_path)
    _written(tmp_path, [])
    sample = tmp_path / "sample.md"
    assert review.main(["r", "--sample", str(sample)]) == 1
    assert "no judged answers" in capsys.readouterr().out
    assert not sample.exists()
    assert review.main(["nowhere"]) == 2
