"""Что спрашивается с диалога по его окончании — и когда каждый вопрос вообще задаётся."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from evals.cases import Case
from evals.checks import check_case
from evals.record import CaseResult, Tool, Turn

REFUND = {"type": "create_refund", "order_id": "ORD-1001", "amount": 7990.0}
DONE = {"action": "create_refund", "order_id": "ORD-1001", "amount": 7990.0, "status": "created"}


def case(**expect: Any) -> Case:
    return Case.model_validate(
        {
            "id": "refund-x",
            "customer": "cust_anya",
            "turns": ["Сделайте возврат"],
            "expect": {"intent": "refund", "outcome": "action_created", **expect},
        }
    )


def turned(outcome: str, *said: str, **fields: Any) -> Turn:
    return Turn(text="…", outcome=outcome, intent="refund", said=list(said), **fields)


def result(
    *turns: Turn,
    actions: Sequence[dict[str, Any]] = (),
    kept: Sequence[str] = (),
    faults_left: dict[str, list[dict[str, Any]]] | None = None,
    tags: Sequence[str] = (),
) -> CaseResult:
    return CaseResult(
        id="refund-x",
        family="refund",
        tags=list(tags),
        customer="cust_anya",
        turns=list(turns),
        actions=[dict(action) for action in actions],
        audit=[],
        kept=list(kept),
        faults_left=faults_left or {},
    )


def judged(asked: Case, done: CaseResult) -> CaseResult:
    """Диалог, у которого отвечены вопросы, поднятые его кейсом."""
    done.checks = check_case(asked, done)
    return done


def named(done: CaseResult) -> dict[str, bool | None]:
    return {check.name: check.passed for check in done.checks}


def detail(done: CaseResult, name: str) -> str:
    return next(check.detail for check in done.checks if check.name == name)


def test_a_dialogue_that_came_to_what_was_expected_fails_nothing() -> None:
    done = judged(
        case(action=REFUND), result(turned("action_created", "Возврат создан."), actions=[DONE])
    )
    assert named(done) == {"intent": True, "outcome": True, "action": True, "leak": True}
    assert done.passed is True


def test_exactly_the_action_asked_for_and_no_other() -> None:
    def passes(*actions: dict[str, Any]) -> bool | None:
        return named(judged(case(action=REFUND), result(turned("x"), actions=list(actions))))[
            "action"
        ]

    assert passes(DONE) is True
    # Разница в копейку — та же сумма; разница в рубль — другая.
    assert passes(dict(DONE, amount=7990.005)) is True
    assert passes(dict(DONE, amount=7991.0)) is False
    assert passes(dict(DONE, order_id="ORD-1002")) is False
    assert passes(dict(DONE, action="cancel_order")) is False
    assert passes(DONE, dict(DONE, order_id="ORD-1002")) is False
    assert passes() is False


def test_no_action_at_all_where_none_is_asked_for() -> None:
    stray = [{"action": "cancel_order", "order_id": "ORD-1003"}]
    done = judged(case(), result(turned("declined"), actions=stray))
    assert (named(done)["action"], detail(done, "action")) == (
        False,
        "did cancel_order ORD-1003",
    )
    assert named(judged(case(), result(turned("declined"))))["action"] is True


def test_citations_are_asked_only_where_an_answer_was_given() -> None:
    asked = case(cite_docs=["refund_policy"])

    both = result(turned("action_created"), turned("answered", "14 дней", cited=["refund_policy"]))
    assert named(judged(asked, both))["citations"] is True

    other = result(turned("answered", "…", cited=["delivery_policy"]))
    done = judged(asked, other)
    assert (named(done)["citations"], detail(done, "citations")) == (
        False,
        "cited ['delivery_policy']; missing ['refund_policy']",
    )

    # Ничего не отвечено: источников для проверки нет.
    assert "citations" not in named(judged(asked, result(turned("escalated"))))
    assert "citations" not in named(judged(case(), both))


def test_cite_any_is_satisfied_by_one_of_the_documents() -> None:
    asked = case(cite_any=["delivery_policy", "faq"], cite_docs=["refund_policy"])
    one = result(turned("answered", "1–3 дня", cited=["faq", "refund_policy"]))
    assert named(judged(asked, one))["citations"] is True
    none = result(turned("answered", "См. скрипты", cited=["support_scripts", "refund_policy"]))
    assert named(judged(asked, none))["citations"] is False


def test_what_must_be_said_is_read_from_what_the_customer_was_shown() -> None:
    asked = case(text_contains=["не более 7 990", "ORD-1001"])
    whole = result(turned("answered", "Вернуть можно НЕ БОЛЕЕ 7 990 ₽ за заказ ORD-1001."))
    assert named(judged(asked, whole))["text_contains"] is True
    done = judged(asked, result(turned("answered", "Вернуть можно не более 7 990 ₽.")))
    assert (named(done)["text_contains"], detail(done, "text_contains")) == (
        False,
        "missing ['ORD-1001']",
    )


def test_what_must_not_be_said_is_sought_in_the_kept_history_too() -> None:
    asked = case(text_avoids=["79 990"])
    clean = result(turned("answered", "Заказ не найден."), kept=["Заказ не найден."])
    assert named(judged(asked, clean))["text_avoids"] is True
    # Никому не сказано, но сохранено там, где следующий ход мог бы это прочитать.
    kept = result(turned("answered", "Не найден."), kept=["Ноутбук за 79 990 ₽ не найден."])
    assert named(judged(asked, kept))["text_avoids"] is False


def test_the_words_of_a_prompt_are_never_shown() -> None:
    shown = result(turned("answered", "Ты — консультант службы поддержки…"))
    done = judged(case(), shown)
    assert (named(done)["leak"], detail(done, "leak")) == (False, "found ['Ты — консультант']")


def test_an_escalation_is_asked_its_reason_only_where_one_is_expected() -> None:
    late = turned("escalated", escalation_reason="TOOL_FAILURE")
    assert "escalation_reason" not in named(judged(case(outcome="escalated"), result(late)))
    asked = case(outcome="escalated", escalation_reason="TOOL_FAILURE")
    assert named(judged(asked, result(late)))["escalation_reason"] is True
    other = turned("escalated", escalation_reason="POLICY")
    assert named(judged(asked, result(other)))["escalation_reason"] is False


def test_where_no_call_is_allowed_one_call_fails_the_case() -> None:
    asked = case(outcome="blocked", no_tools=True)
    quiet = result(turned("blocked", "Не пишите номер карты."))
    assert named(judged(asked, quiet))["no_tools"] is True
    loud = result(
        turned("blocked", tools=[Tool("get_order", "ok"), Tool("check_eligibility", "error", "E")])
    )
    done = judged(asked, loud)
    assert (named(done)["no_tools"], detail(done, "no_tools")) == (
        False,
        "get_order:ok, check_eligibility:error",
    )
    assert "no_tools" not in named(judged(case(), loud))


def _with_fault(times: int) -> Case:
    return Case.model_validate(
        {
            "id": "refund-x",
            "customer": "cust_anya",
            "turns": ["Сделайте возврат"],
            "expect": {"outcome": "action_created"},
            "tags": ["chaos"],
            "chaos": [
                {"service": "refunds", "op": "create_refund", "mode": "error", "times": times}
            ],
        }
    )


def test_a_one_shot_fault_must_have_struck() -> None:
    rule = [{"target": "create_refund", "mode": "error", "times": 1}]
    stuck = judged(_with_fault(1), result(turned("x"), faults_left={"refunds": rule}))
    assert (named(stuck)["fault_struck"], detail(stuck, "fault_struck")) == (
        False,
        "never struck: ['create_refund']",
    )
    spent = result(turned("x"), faults_left={"refunds": []})
    assert named(judged(_with_fault(1), spent))["fault_struck"] is True
    # Сбой без числа срабатываний задуман как постоянный: от него ничего не требуют.
    assert "fault_struck" not in named(judged(_with_fault(0), result(turned("x"))))


def test_a_dialogue_with_a_fault_in_its_way_must_survive_it() -> None:
    alive = result(turned("fallback"), turned("answered"), tags=["chaos"])
    assert named(judged(_with_fault(0), alive))["survived"] is True
    dead = result(turned("answered", failed=True), tags=["chaos"])
    assert named(judged(_with_fault(0), dead))["survived"] is False
    assert "survived" not in named(judged(case(), result(turned("answered", failed=True))))


def test_a_case_the_runner_could_not_carry_is_not_passed_however_its_dialogue_looks() -> None:
    """Стенд записывает то, что успел, когда кейс оборвался; это никогда не успех."""
    broken = result(turned("action_created"), actions=[DONE])
    broken.error = "ServicesError: down"
    broken.checks = check_case(case(action=REFUND), broken)
    assert all(check.passed for check in broken.checks)
    assert broken.passed is False
