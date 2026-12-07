"""Refund eligibility rules. They mirror the active version of the refund policy."""

from __future__ import annotations

from mocks.common.clock import Clock
from mocks.orders_service.models import Order
from mocks.refunds_service.models import EligibilityCode, EligibilityResponse


def evaluate(
    order: Order, already_refunded: bool, window_days: int, clock: Clock
) -> EligibilityResponse:
    policy_ref = f"refund_policy:window_days={window_days}"

    def result(eligible: bool, code: EligibilityCode, max_amount: float) -> EligibilityResponse:
        return EligibilityResponse(
            eligible=eligible,
            code=code,
            max_amount=max_amount,
            currency=order.currency,
            policy_ref=policy_ref,
        )

    if order.status != "delivered" or order.delivered_at is None:
        return result(False, "ORDER_NOT_DELIVERED", 0.0)
    if already_refunded:
        return result(False, "ALREADY_REFUNDED", 0.0)
    if Clock.age_in_days(order.delivered_at, clock.now()) > window_days:
        return result(False, "RETURN_WINDOW_CLOSED", 0.0)
    return result(True, "OK", order.paid_amount)
