"""Инвариант I1: необратимое действие выполняется только с согласием именно на это действие,
только для заказа самого клиента и с одобрением оператора, когда вариант этого требует.

Проверка — это код, а не строчка в промпте. Исполнитель
вызывает `authorize` прямо перед инструментом.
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

#: Действия, которые клиент должен подтвердить и которые меняют что-то в сервисах.
IRREVERSIBLE_ACTIONS = ("create_refund", "cancel_order")
READ_ONLY_TOOLS = ("orders.get_order", "refunds.check_eligibility")


class ActionRefused(Exception):
    def __init__(self, refusal: Refusal) -> None:
        super().__init__(refusal)
        self.refusal = refusal


class Pending(Protocol):
    """Что исполнитель собирается выполнить."""

    action: str
    order_id: str
    reason: str | None
    amount: float | None
    currency: str | None
    #: Записывается в момент подготовки действия. Проверка читает поля, а не его.
    fingerprint: str
    idempotency_key: str


@dataclass(frozen=True, slots=True)
class Proof:
    """Что сценарий установил к моменту, когда исполнитель запросил разрешение."""

    decision: str | None
    confirmed_fingerprint: str | None
    #: Заказ, который сервис вернул в этом сценарии, и клиент, названный его владельцем.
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
    """Меняется от каждого поля действия: другая
    сумма, причина или заказ требуют нового согласия."""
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
    """Бросает `ActionRefused`, если не выполнено хотя бы одно условие инварианта I1."""
    if proof.decision != "confirm":
        raise ActionRefused("NOT_CONFIRMED")
    # Отпечаток снимается с действия в его нынешнем виде:
    # сохранённый может оказаться старее полей рядом с ним.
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
