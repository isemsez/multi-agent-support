"""Invariant I1: an irreversible action runs only with consent to that very action, on the
customer's own order, with the operator's approval when the variant demands it.

The check is code, not a line in a prompt. The executor calls `authorize` right before the tool.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Protocol

from app.integrations.tools import idempotency_key

Refusal = Literal[
    "NOT_CONFIRMED",
    "FINGERPRINT_MISMATCH",
    "OWNERSHIP_UNPROVEN",
    "APPROVAL_MISSING",
    "APPROVAL_EXPIRED",
    "WRONG_KEY",
]

FINGERPRINT_LENGTH = 16

#: Actions the customer must approve and that change something in the services.
IRREVERSIBLE_ACTIONS = ("create_refund", "cancel_order")
READ_ONLY_TOOLS = ("orders.get_order", "refunds.check_eligibility")


class ActionRefused(Exception):
    def __init__(self, refusal: Refusal) -> None:
        super().__init__(refusal)
        self.refusal = refusal


class Pending(Protocol):
    """What the executor is about to run."""

    action: str
    order_id: str
    reason: str | None
    amount: float | None
    currency: str | None
    #: Written when the action was prepared. The check reads the fields, not this.
    fingerprint: str
    idempotency_key: str


@dataclass(frozen=True, slots=True)
class Proof:
    """What the scenario established before the executor asked for permission."""

    decision: str | None
    confirmed_fingerprint: str | None
    #: The order the service returned in this scenario, and the customer it named as its owner.
    order_id_read: str | None = None
    order_owner: str | None = None
    approval_status: str | None = None
    approval_expires_at: datetime | None = None
    now: datetime | None = None


def fingerprint(
    action: str,
    order_id: str,
    *,
    amount: float | None = None,
    currency: str | None = None,
    reason: str | None = None,
) -> str:
    """Changes with every field of the action: another amount, reason or order needs new consent."""
    canonical = "|".join(
        [
            action,
            order_id,
            "" if reason is None else reason.strip().casefold(),
            "" if amount is None else f"{amount:.2f}",
            currency or "",
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:FINGERPRINT_LENGTH]


def authorize(
    pending: Pending,
    proof: Proof,
    *,
    customer_id: str,
    conversation_id: str,
    scenario_id: str,
    approval_required: bool = False,
    clock: Callable[[], datetime] | None = None,
) -> None:
    """Raise `ActionRefused` unless every condition of invariant I1 holds."""
    if proof.decision != "confirm":
        raise ActionRefused("NOT_CONFIRMED")
    # The fingerprint is read off the action as it stands now: the stored one may be older
    # than the fields next to it.
    current = fingerprint(
        pending.action,
        pending.order_id,
        amount=pending.amount,
        currency=pending.currency,
        reason=pending.reason,
    )
    if proof.confirmed_fingerprint is None or proof.confirmed_fingerprint != current:
        raise ActionRefused("FINGERPRINT_MISMATCH")
    if proof.order_id_read != pending.order_id or proof.order_owner != customer_id:
        raise ActionRefused("OWNERSHIP_UNPROVEN")
    if approval_required:
        if proof.approval_status != "approved":
            raise ActionRefused("APPROVAL_MISSING")
        if proof.approval_expires_at is not None:
            now = proof.now if proof.now is not None else (clock or _utc_now)()
            if proof.approval_expires_at <= now:
                raise ActionRefused("APPROVAL_EXPIRED")
    expected = idempotency_key(conversation_id, scenario_id, pending.action)
    if pending.idempotency_key != expected:
        raise ActionRefused("WRONG_KEY")


def _utc_now() -> datetime:
    return datetime.now(UTC)


__all__ = [
    "IRREVERSIBLE_ACTIONS",
    "READ_ONLY_TOOLS",
    "ActionRefused",
    "Pending",
    "Proof",
    "Refusal",
    "authorize",
    "fingerprint",
]
