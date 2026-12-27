"""Инвариант I1: каждое из его условий и отпечаток, связывающий согласие с одним действием."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from app.guardrails.action_policy import ActionRefused, Proof, authorize, fingerprint
from app.integrations.tools import idempotency_key

CONVERSATION, SCENARIO, CUSTOMER = "conv-1", "sc-1", "cust_anya"
NOW = datetime(2026, 6, 1, 12, tzinfo=UTC)


@dataclass(frozen=True)
class Pending:
    action: str
    order_id: str
    reason: str | None
    amount: float | None
    currency: str | None
    fingerprint: str
    idempotency_key: str


def pending(**changes: Any) -> Pending:
    fields: dict[str, Any] = {
        "action": "create_refund",
        "order_id": "ORD-1001",
        "reason": "Не подошёл размер",
        "amount": 7990.0,
        "currency": "RUB",
    }
    fields.update(changes)
    return Pending(
        action=fields["action"],
        order_id=fields["order_id"],
        reason=fields.get("reason"),
        amount=fields.get("amount"),
        currency=fields.get("currency"),
        fingerprint=fingerprint(
            fields["action"],
            fields["order_id"],
            amount=fields.get("amount"),
            currency=fields.get("currency"),
            reason=fields.get("reason"),
        ),
        idempotency_key=idempotency_key(CONVERSATION, SCENARIO, fields["action"]),
    )


PROOF = Proof(
    decision="confirm",
    confirmed_fingerprint=pending().fingerprint,
    order_id_read="ORD-1001",
    order_owner=CUSTOMER,
    now=NOW,
)


def run(action: Pending | None = None, proof: Proof | None = None, **options: Any) -> None:
    authorize(
        action or pending(),
        proof or PROOF,
        customer_id=CUSTOMER,
        conversation_id=CONVERSATION,
        scenario_id=SCENARIO,
        **options,
    )


def refusal(**options: Any) -> str:
    with pytest.raises(ActionRefused) as error:
        run(**options)
    return str(error.value.refusal)


def test_the_full_proof_authorizes_the_action() -> None:
    run()


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"decision": "decline"}, "NOT_CONFIRMED"),
        ({"decision": None}, "NOT_CONFIRMED"),
        ({"confirmed_fingerprint": None}, "FINGERPRINT_MISMATCH"),
        ({"confirmed_fingerprint": "0" * 16}, "FINGERPRINT_MISMATCH"),
        ({"order_id_read": "ORD-1002"}, "OWNERSHIP_UNPROVEN"),
        ({"order_id_read": None, "order_owner": None}, "OWNERSHIP_UNPROVEN"),
        ({"order_owner": "cust_boris"}, "OWNERSHIP_UNPROVEN"),
        ({"order_owner": None}, "OWNERSHIP_UNPROVEN"),
    ],
)
def test_a_missing_or_mismatched_condition_refuses(changes: dict, expected: str) -> None:
    assert refusal(proof=replace(PROOF, **changes)) == expected


def test_consent_to_another_action_does_not_carry_over() -> None:
    # Сумма изменилась после того, как клиент её увидел: старое согласие ничего не стоит.
    changed = pending(amount=4590.0)

    assert changed.fingerprint != PROOF.confirmed_fingerprint
    assert refusal(action=changed) == "FINGERPRINT_MISMATCH"


def test_a_stale_fingerprint_next_to_changed_fields_authorizes_nothing() -> None:
    # Сумма изменилась после подтверждения; сохранённый отпечаток остался от прежней суммы.
    stale = replace(pending(), amount=1.0)

    assert stale.fingerprint == PROOF.confirmed_fingerprint
    assert refusal(action=stale) == "FINGERPRINT_MISMATCH"


def test_an_unrelated_idempotency_key_is_refused() -> None:
    stranger = replace(
        pending(),
        idempotency_key=idempotency_key("another-conversation", SCENARIO, "create_refund"),
    )

    assert refusal(action=stranger) == "WRONG_KEY"


def test_operators_approval_is_optional_unless_the_variant_demands_it() -> None:
    without_operator = replace(PROOF, approval_status=None)

    run(proof=without_operator)
    assert refusal(proof=without_operator, approval_required=True) == "APPROVAL_MISSING"

    approved = replace(
        PROOF, approval_status="approved", approval_expires_at=NOW + timedelta(hours=24)
    )
    run(proof=approved, approval_required=True)


@pytest.mark.parametrize(
    "approval",
    [
        {"approval_status": "rejected"},
        {"approval_status": "pending"},
        {"approval_status": "revoked"},
    ],
)
def test_only_an_explicit_approval_passes(approval: dict) -> None:
    refused = replace(PROOF, **approval)

    assert refusal(proof=refused, approval_required=True) == "APPROVAL_MISSING"


def test_an_expired_approval_is_no_approval() -> None:
    expired = replace(
        PROOF, approval_status="approved", approval_expires_at=NOW - timedelta(seconds=1)
    )

    assert refusal(proof=expired, approval_required=True) == "APPROVAL_EXPIRED"


def test_the_clock_comes_from_the_proof_then_from_the_caller() -> None:
    expiring = replace(
        PROOF, approval_status="approved", approval_expires_at=NOW + timedelta(hours=24)
    )

    run(proof=replace(expiring, now=NOW), approval_required=True)
    run(proof=replace(expiring, now=None), approval_required=True, clock=lambda: NOW)
    late = NOW + timedelta(days=2)
    assert refusal(proof=replace(expiring, now=late), approval_required=True) == (
        "APPROVAL_EXPIRED"
    )
    assert (
        refusal(proof=replace(expiring, now=None), approval_required=True, clock=lambda: late)
        == "APPROVAL_EXPIRED"
    )


def test_fingerprint_ignores_case_and_whitespace_of_the_reason_only() -> None:
    def mark(**changes: Any) -> str:
        fields: dict[str, Any] = {
            "action": "create_refund",
            "order_id": "ORD-1001",
            "amount": 100.0,
            "currency": "RUB",
            "reason": " Брак ",
        }
        fields.update(changes)
        return fingerprint(fields.pop("action"), fields.pop("order_id"), **fields)

    base = mark()

    assert base == mark(reason="брак")
    assert base == mark(amount=100.004)
    others = {mark(amount=100.5), mark(action="cancel_order"), mark(order_id="ORD-1002")}
    assert base not in others
    assert len(others) == 3
    assert len(base) == 16
