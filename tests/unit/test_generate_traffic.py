"""The made-up dialogues: the same for the same seed, about the customers' own orders, fit for what
they ask."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

import pytest

from app.orchestrator.rules import keyword_intent
from scripts import generate_traffic
from scripts.generate_traffic import NO, OPENERS, YES, Dialogue, generate

ORDERS: Sequence[dict[str, Any]] = json.loads(generate_traffic.SEED.read_text(encoding="utf-8"))[
    "orders"
]


@pytest.mark.parametrize("family", ["order_status", "refund", "cancel", "faq"])
def test_what_a_family_says_is_heard_as_that_family_by_the_rules(family: str) -> None:
    """A dialogue goes where its family goes even without a model — the first live traffic found
    two openers that did not."""
    heard = {keyword_intent(opener.format(order="ORD-1001")) for opener in OPENERS[family]}

    assert heard == {family}
    assert all(
        keyword_intent(opener) in (None, "faq") for opener in generate_traffic.OPENERS["other"]
    )


def test_the_same_seed_makes_the_same_dialogues_and_another_seed_other_ones() -> None:
    first, again, other = (
        generate(20, ORDERS, seed=3),
        generate(20, ORDERS, seed=3),
        generate(20, ORDERS, seed=4),
    )

    assert first == again
    assert [dialogue.turns for dialogue in first] != [dialogue.turns for dialogue in other]


def test_the_families_follow_their_share_to_the_whole_dialogue() -> None:
    def shares(count: int) -> dict[str, int]:
        return dict(Counter(dialogue.family for dialogue in generate(count, ORDERS)))

    # 60 dialogues: a quarter about the status, 30 % refunds, 15 % cancellations, a fifth questions.
    assert shares(60) == {
        "order_status": 15,
        "refund": 18,
        "cancel": 9,
        "faq": 12,
        "other": 6,
    }
    # Seven: the two largest remainders — the status and the rest — get the dialogues left over.
    assert shares(7) == {"order_status": 2, "refund": 2, "cancel": 1, "faq": 1, "other": 1}


def test_an_order_is_the_customers_own_and_fit_for_what_they_ask() -> None:
    by_id = {order["id"]: order for order in ORDERS}
    wanted = {"refund": {"delivered"}, "cancel": {"processing"}}

    for dialogue in generate(200, ORDERS):
        if dialogue.family in ("faq", "other"):
            continue
        order = by_id[re.search(r"ORD-\d{4}", dialogue.turns[0]).group()]  # type: ignore[union-attr]
        assert order["customer_id"] == dialogue.customer
        if dialogue.family in wanted:
            assert order["status"] in wanted[dialogue.family]


def test_a_refund_comes_with_a_reason_and_a_confirmation_and_a_cancellation_with_one() -> None:
    dialogues = generate(100, ORDERS)
    confirmations = [
        d.answers["confirmation"] for d in dialogues if d.family in ("refund", "cancel")
    ]
    refunds = [d for d in dialogues if d.family == "refund"]

    assert all(answer in YES + NO for answer in confirmations)
    # About one in five is a no: a dialogue where the customer thinks better of it.
    assert 0 < sum(answer in NO for answer in confirmations) < len(confirmations)
    assert all(d.answers["reason"] and len(d.answers) == 2 for d in refunds)
    assert all(not d.answers for d in dialogues if d.family in ("order_status", "faq", "other"))


def test_a_line_of_the_file_says_who_speaks_and_what_they_answer(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "traffic.jsonl"

    assert generate_traffic.main(["--count", "5", "--out", str(path)]) == 0
    lines = path.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 5
    read = [json.loads(line) for line in lines]
    assert all(set(plan) == {"id", "customer", "family", "turns", "answers"} for plan in read)
    assert [Dialogue(**plan).line() for plan in read] == lines
    assert Dialogue("cust_anya", "faq", ["Сколько стоит доставка?"], "gen-faq-0001").line() == (
        '{"id": "gen-faq-0001", "customer": "cust_anya", "family": "faq", "turns": '
        '["Сколько стоит доставка?"], "answers": {}}'
    )

    assert "5 dialogues written" in capsys.readouterr().out
    assert generate_traffic.main(["--count", "3", "--out", "-"]) == 0
    assert capsys.readouterr().out.count("\n") == 3
