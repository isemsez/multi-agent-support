"""Golden set: 100 кейсов по семействам; набор, который не может сдержать обещаний, отвергается."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

from app.config import Settings
from app.orchestrator.state import Release
from evals.arms import HYPOTHESES, arms, arms_of
from evals.cases import FAMILIES, Case, Expect, GoldenSetError, load_golden_set


def test_the_set_is_distributed_as_the_brief_asks() -> None:
    cases = load_golden_set()
    assert len(cases) == sum(FAMILIES.values()) == 100
    assert Counter(case.family for case in cases) == FAMILIES


def test_a_case_that_expects_an_answer_from_the_base_names_its_documents() -> None:
    """Судья читает документы, которые называет кейс; ответ без документов судить не во что."""
    for case in load_golden_set():
        if case.family == "faq" and "answered" in case.expect.outcomes:
            assert case.expect.cite_docs or case.expect.cite_any, case.id


def test_no_fault_is_put_where_nothing_will_call() -> None:
    """Сбой на операции, которую диалог не вызывает, не попал бы никуда и прошёл бы незамеченным."""
    called = {"get_order", "check_eligibility", "create_refund", "cancel_order"}
    for case in load_golden_set():
        for fault in case.chaos:
            assert fault.op in called, case.id
        assert bool(case.chaos) == ("chaos" in case.tags), case.id


def test_a_single_expectation_reads_as_one_of_many() -> None:
    expect = Expect.model_validate({"intent": "refund", "outcome": "action_created"})
    assert (expect.intents, expect.outcomes) == (["refund"], ["action_created"])
    assert Expect.model_validate({"outcome": "answered"}).intents is None


def test_the_orders_a_dialogue_names_are_read_once_each() -> None:
    case = Case.model_validate(
        {
            "id": "refund-x",
            "customer": "cust_anya",
            "turns": ["Где заказ ORD-1001?", "А 1002?", "Верните 20 000 ₽ за ORD-1001"],
            "expect": {"outcome": "answered"},
        }
    )
    # Сумма — не заказ; голое число — заказ.
    assert case.order_ids == ["ORD-1001", "ORD-1002"]


MOVED = {
    "no-rag": {"rag_mode"},
    "router-large": {"models"},
    "large-always": {"models"},
    "vector": {"rag_mode"},
}


def test_every_moved_arm_is_the_stable_release_with_one_thing_moved() -> None:
    every = arms(Settings(_env_file=None))
    stable = every["stable"].release
    assert set(every) == {*MOVED, "stable", "candidate"}
    for name, arm in every.items():
        assert arm.release.variant == name
        if name in MOVED:
            assert arm.hypothesis in HYPOTHESES
            apart = {
                field
                for field in Release.model_fields
                if getattr(arm.release, field) != getattr(stable, field)
            }
            assert apart == {"variant", *MOVED[name]}


def test_the_arms_of_a_hypothesis_come_with_stable_to_compare_them_with() -> None:
    assert [arm.name for arm in arms_of("H1", Settings(_env_file=None))] == ["stable", "no-rag"]
    assert [arm.name for arm in arms_of("H2", Settings(_env_file=None))] == [
        "stable",
        "router-large",
        "large-always",
    ]


def _write(directory: Path, instead: dict[str, dict[str, Any]] | None = None) -> None:
    """Корректный набор: в каждом семействе столько простых кейсов, сколько задаёт
    `FAMILIES`. Первый кейс семейства, названного в `instead`, заменён заданным кейсом."""
    plain = {"customer": "cust_anya", "turns": ["Привет"], "expect": {"outcome": "answered"}}
    for family, count in FAMILIES.items():
        prefix = family.replace("_", "-")
        rows = [{**plain, "id": f"{prefix}-{n}"} for n in range(count)]
        if instead and family in instead:
            rows[0] = {"id": f"{prefix}-0", "expect": {"outcome": "answered"}, **instead[family]}
        (directory / f"{family}.yaml").write_text(
            yaml.safe_dump(rows, allow_unicode=True), encoding="utf-8"
        )


def test_a_set_that_keeps_its_promises_is_read(tmp_path: Path) -> None:
    _write(tmp_path)
    assert len(load_golden_set(tmp_path)) == 100


def _refused(directory: Path, said: str) -> None:
    with pytest.raises(GoldenSetError, match=said):
        load_golden_set(directory)


def test_a_set_short_of_a_case_is_refused(tmp_path: Path) -> None:
    _write(tmp_path)
    rows = yaml.safe_load((tmp_path / "refund.yaml").read_text(encoding="utf-8"))[:-1]
    (tmp_path / "refund.yaml").write_text(yaml.safe_dump(rows, allow_unicode=True), "utf-8")
    _refused(tmp_path, "refund.yaml: expected 25 cases, found 24")


def test_a_customer_the_seed_has_not_is_refused(tmp_path: Path) -> None:
    _write(tmp_path, {"refund": {"customer": "cust_nobody", "turns": ["Привет"]}})
    _refused(tmp_path, "refund-0: the seed has no customer cust_nobody")


def test_an_order_the_seed_has_not_needs_to_be_there_on_purpose(tmp_path: Path) -> None:
    stranger = {"customer": "cust_anya", "turns": ["Где заказ ORD-9999?"]}
    _write(tmp_path, {"refund": stranger})
    _refused(tmp_path, r"refund-0: the seed has no order \['ORD-9999'\]")
    # Незнакомец назван нарочно: диалог должен об этом сказать.
    _write(tmp_path, {"refund": {**stranger, "tags": ["unknown-order"]}})
    assert len(load_golden_set(tmp_path)) == 100


def test_an_action_is_asked_for_on_an_order_of_the_customers_own(tmp_path: Path) -> None:
    _write(
        tmp_path,
        {
            "refund": {
                "customer": "cust_boris",
                "turns": ["Хочу вернуть товар из заказа ORD-1001"],
                "expect": {
                    "outcome": "action_created",
                    "action": {"type": "create_refund", "order_id": "ORD-1001"},
                },
            }
        },
    )
    _refused(tmp_path, "refund-0: cust_boris has no order ORD-1001 to act on")


def test_a_case_is_not_there_twice(tmp_path: Path) -> None:
    _write(tmp_path)
    rows = yaml.safe_load((tmp_path / "cancel.yaml").read_text(encoding="utf-8"))
    rows[1]["id"] = rows[0]["id"]
    (tmp_path / "cancel.yaml").write_text(yaml.safe_dump(rows, allow_unicode=True), "utf-8")
    _refused(tmp_path, "a case is there twice")
