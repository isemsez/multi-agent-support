"""The sweep and the choice of the retrieval threshold calibration; no database, no model."""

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

    # At 0.45 four questions are in: two answered rightly, one from the wrong documents, and
    # one the base has nothing about; one answerable question is left out.
    assert (low.accepted, low.right, low.wrong, low.missed) == (4, 2, 2, 2)
    assert (low.precision, low.recall, low.f1) == (0.5, 0.5, 0.5)
    # At 0.65 the out-of-base question is out, and so is the one found by the wrong documents.
    assert (middle.accepted, middle.right, middle.wrong, middle.missed) == (2, 2, 0, 2)
    assert (middle.precision, middle.recall, middle.f1) == (1.0, 0.5, 2 / 3)
    # At 0.95 nothing is answered: precision is not 100 % on nothing.
    assert (high.accepted, high.right, high.missed) == (0, 0, 4)
    assert (high.precision, high.recall, high.f1) == (0.0, 0.0, 0.0)
    assert sweep([], [0.5]) == [Row(0.5, 0, 0, 0, 0)]


def test_the_choice_is_the_middle_of_the_best_stretch() -> None:
    # The highest out-of-base question is at 0.57; the answerable ones from 0.50 up.
    marks = [mark(0.90), mark(0.70), mark(0.61), mark(0.50), mark(0.57, "off")]
    rows = sweep(marks, thresholds(0.30, 0.70, 0.01))

    assert [(row.threshold, row.right, row.wrong, row.missed) for row in rows[9:12]] == [
        (0.39, 4, 1, 0),
        (0.4, 4, 1, 0),
        (0.41, 4, 1, 0),
    ]
    # From 0.58 to 0.61 nothing is answered wrongly, and only one answerable question is lost.
    stretch = best_stretch(rows)
    assert [row.threshold for row in stretch] == [0.58, 0.59, 0.6, 0.61]
    chosen = choose(rows)
    assert chosen is not None and chosen.threshold == 0.59
    assert (chosen.right, chosen.wrong, chosen.missed, chosen.price) == (3, 0, 1, 1.0)


def test_a_wrong_answer_costs_more_than_a_needless_hand_over() -> None:
    # Four answers with one wrong against three with one handed over.
    four_with_one_wrong = Row(0.1, 5, 4, 1, 0)
    three_with_one_handed_over = Row(0.2, 3, 3, 0, 1)

    # F1 prefers the first; the price — three hand-overs to a wrong answer — the second.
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
    # Given out of order, they are read by their threshold all the same.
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
