"""Перебор и выбор калибровки порога поиска; ни базы данных, ни модели."""

from __future__ import annotations

from typing import Literal

from evals.cases import Case
from scripts.calibrate_retrieval import (
    Mark,
    Row,
    best_stretch,
    choose,
    questions,
    sweep,
    thresholds,
)

Kind = Literal["hit", "wrong", "off"]


def mark(score: float, kind: Kind = "hit") -> Mark:
    return Mark("…", score, kind)


def case(case_id: str, family: str, **expect: object) -> Case:
    return Case.model_validate(
        {
            "id": case_id,
            "family": family,
            "customer": "cust_anya",
            "turns": ["Вопрос"],
            "expect": {"outcome": "answered", **expect},
        }
    )


def test_a_threshold_is_judged_by_what_it_would_have_answered() -> None:
    marks = [mark(0.90), mark(0.70), mark(0.60, "wrong"), mark(0.50, "off"), mark(0.40)]

    low, middle, high = sweep(marks, [0.45, 0.65, 0.95])

    # При 0.45 внутрь попадают четыре вопроса: два отвечены верно, один по неверным
    # документам, один о том, о чём в базе нет ничего. Один ответимый вопрос остаётся вне.
    assert (low.accepted, low.right, low.wrong, low.missed) == (4, 2, 2, 2)
    assert (low.precision, low.recall, low.f1) == (0.5, 0.5, 0.5)
    # При 0.65 вопрос не из базы выбывает, и вместе с ним вопрос, найденный по неверным документам.
    assert (middle.accepted, middle.right, middle.wrong, middle.missed) == (2, 2, 0, 2)
    assert (middle.precision, middle.recall, middle.f1) == (1.0, 0.5, 2 / 3)
    # При 0.95 не отвечается ничего: точность не 100 %, когда нет ответов.
    assert (high.accepted, high.right, high.missed) == (0, 0, 4)
    assert (high.precision, high.recall, high.f1) == (0.0, 0.0, 0.0)
    assert sweep([], [0.5]) == [Row(0.5, 0, 0, 0, 0)]


def test_the_choice_is_the_middle_of_the_best_stretch() -> None:
    # Самый высокий вопрос не из базы — на 0.57; ответимые — от 0.50 и выше.
    marks = [mark(0.90), mark(0.70), mark(0.61), mark(0.50), mark(0.57, "off")]
    rows = sweep(marks, thresholds(0.30, 0.70, 0.01))

    assert [(row.threshold, row.right, row.wrong, row.missed) for row in rows[9:12]] == [
        (0.39, 4, 1, 0),
        (0.4, 4, 1, 0),
        (0.41, 4, 1, 0),
    ]
    # От 0.58 до 0.61 неверных ответов нет, и теряется лишь один ответимый вопрос.
    stretch = best_stretch(rows)
    assert [row.threshold for row in stretch] == [0.58, 0.59, 0.6, 0.61]
    chosen = choose(rows)
    assert chosen is not None and chosen.threshold == 0.59
    assert (chosen.right, chosen.wrong, chosen.missed, chosen.price) == (3, 0, 1, 1.0)


def test_a_wrong_answer_costs_more_than_a_needless_hand_over() -> None:
    # Четыре ответа с одним неверным против трёх с одной передачей оператору.
    four_with_one_wrong = Row(0.1, 5, 4, 1, 0)
    three_with_one_handed_over = Row(0.2, 3, 3, 0, 1)

    # F1 предпочитает первое; если считать цену — три передачи
    # оператору против одного неверного ответа, — лучше второе.
    assert four_with_one_wrong.f1 > three_with_one_handed_over.f1
    assert (four_with_one_wrong.price, three_with_one_handed_over.price) == (3.0, 1.0)
    assert choose([four_with_one_wrong, three_with_one_handed_over]) is three_with_one_handed_over


def test_where_the_lowest_price_comes_in_two_stretches_the_wider_one_is_chosen() -> None:
    rows = [
        Row(0.1, 2, 2, 0, 1),
        Row(0.2, 2, 2, 0, 1),
        Row(0.3, 3, 2, 1, 1),
        Row(0.4, 3, 2, 1, 1),
        Row(0.5, 3, 2, 1, 1),
        Row(0.6, 2, 2, 0, 1),
        Row(0.7, 2, 2, 0, 1),
        Row(0.8, 2, 2, 0, 1),
    ]
    assert [row.price for row in rows] == [1.0, 1.0, 4.0, 4.0, 4.0, 1.0, 1.0, 1.0]

    assert best_stretch(rows) == rows[5:]
    assert choose(rows) == rows[6]
    # Данные не по порядку, они всё равно читаются по своему порогу.
    assert choose(list(reversed(rows))) == rows[6]


def test_nothing_to_choose_from() -> None:
    assert choose([]) is None
    assert best_stretch([]) == []
    assert sweep([mark(0.5)], []) == []


def test_thresholds_run_by_step_and_end_where_told() -> None:
    assert thresholds(0.30, 0.32, 0.01) == [0.3, 0.31, 0.32]
    assert thresholds(0.5, 0.5, 0.01) == [0.5]
    assert len(thresholds(0.30, 0.90, 0.01)) == 61


def test_the_labelled_questions_are_the_ones_the_golden_set_names() -> None:
    named = case("faq-a", "faq", cite_docs=["refund_policy"], cite_any=[])
    either = case("faq-b", "faq", cite_docs=[], cite_any=["faq", "delivery_policy"])
    out_of_scope = case("faq-c", "faq", outcome="escalated")
    action = case("refund-d", "refund")

    labelled = questions([named, either, out_of_scope, action], ["Как приготовить борщ?"])

    assert labelled == [
        ("Вопрос", ("refund_policy",)),
        ("Вопрос", ("faq", "delivery_policy")),
        ("Как приготовить борщ?", ()),
    ]
