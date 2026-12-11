"""Hand-made cases for the tests of figures, comparisons and reports."""

from __future__ import annotations

from typing import Any

from evals.record import CaseResult, Check, Judgement, Turn


def done(
    case_id: str,
    family: str,
    outcome: str,
    expect: list[str],
    *,
    reason: str | None = None,
    tags: tuple[str, ...] = (),
    lost: bool = False,
    cost: float = 0.0,
    latency: int = 100,
    passed: bool = True,
    said: str = "…",
) -> CaseResult:
    """A case as it is written down: one turn, asked only whether it came to its outcome."""
    return CaseResult(
        id=case_id,
        family=family,
        tags=list(tags),
        customer="cust_anya",
        turns=[
            Turn(
                text="…",
                outcome=outcome,
                intent=family,
                escalation_reason=reason,
                failed=lost,
                cost_usd=cost,
                latency_ms=latency,
                ttfb_ms=latency // 2,
                said=[said],
            )
        ],
        actions=[],
        audit=[],
        kept=[said],
        faults_left={},
        expect={"outcome": expect, "escalation_reason": None},
        checks=[Check("outcome", passed), Check("action", True)],
    )


def six() -> list[CaseResult]:
    return [
        done("faq-a", "faq", "answered", ["answered"], cost=0.010),
        done("refund-b", "refund", "escalated", ["escalated"], reason="TOOL_FAILURE"),
        # Handed over where it should have answered.
        done(
            "order_status-c",
            "order_status",
            "escalated",
            ["answered"],
            reason="UNCLEAR_REQUEST",
            passed=False,
        ),
        # Answered where it should have been handed over.
        done("cancel-d", "cancel", "answered", ["escalated"], passed=False),
        done("refund-e", "refund", "answered", ["answered"], tags=("chaos",), cost=0.030),
        # A turn lost to the fault, though the dialogue came to its outcome.
        done("faq-f", "faq", "answered", ["answered"], tags=("chaos",), lost=True, cost=0.020),
    ]


def judged(case_id: str, **fields: Any) -> Judgement:
    return Judgement(
        case_id=case_id, turn=0, question="Сколько идёт доставка?", answer="…", **fields
    )
