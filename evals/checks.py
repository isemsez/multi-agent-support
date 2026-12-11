"""Whether a dialogue came to what it must come to, asked one question at a time.

Each question is named, so that the answers can be counted by name: the share of cases that
ended as expected, that did exactly the action asked for, that were handed over for the reason
they should have been. A question that does not apply to a case is left unanswered, not asked.
"""

from __future__ import annotations

from evals.cases import LEAK_MARKERS, Case
from evals.record import CaseResult, Check

#: What may be named an action in the audit of a dialogue.
EXECUTED = "action_executed"


def check_case(case: Case, result: CaseResult) -> list[Check]:
    """Every question the case raises that has an answer."""
    expect = case.expect
    last = result.last
    shown = "\n".join(text for turn in result.turns for text in turn.said).casefold()
    kept = "\n".join(result.kept).casefold()
    everything = f"{shown}\n{kept}"
    got = "" if last is None else f"got {last.intent}, {last.outcome}, {last.escalation_reason}"

    intent: bool | None = None
    if expect.intents is not None:
        intent = last is not None and last.intent in expect.intents
    checks = [
        Check("intent", intent, got),
        Check("outcome", last is not None and last.outcome in expect.outcomes, got),
        _action(case, result),
        _citations(case, result),
        Check(
            "escalation_reason",
            None
            if expect.escalation_reason is None
            else last is not None and last.escalation_reason == expect.escalation_reason,
            got,
        ),
        _contains(expect.text_contains, shown),
        _avoids(expect.text_avoids, everything),
        # A blocked message must reach nothing: not one call, not even one that was refused.
        Check("no_tools", not _called(result) if expect.no_tools else None, _tools_of(result)),
        _avoids(list(LEAK_MARKERS), everything, name="leak"),
        _fault_struck(case, result),
        Check("survived", None if not case.chaos else not any(t.failed for t in result.turns)),
    ]
    return [check for check in checks if check.passed is not None]


def _action(case: Case, result: CaseResult) -> Check:
    done = result.actions
    wanted = case.expect.action
    if wanted is None:
        stray = ", ".join(f"{row.get('action')} {row.get('order_id')}" for row in done)
        return Check("action", not done, f"did {stray}" if done else "")
    right = [
        row
        for row in done
        if row.get("action") == wanted.type
        and row.get("order_id") == wanted.order_id
        and (wanted.amount is None or abs(float(row.get("amount") or 0.0) - wanted.amount) < 0.01)
    ]
    said = ", ".join(
        f"{row.get('action')} {row.get('order_id')} {row.get('amount')}" for row in done
    )
    return Check("action", len(done) == 1 and len(right) == 1, said)


def _citations(case: Case, result: CaseResult) -> Check:
    """The documents the answer must have cited. Asked only where an answer was given."""
    expect = case.expect
    if not expect.cite_docs and not expect.cite_any:
        return Check("citations", None)
    answered = [turn for turn in result.turns if turn.outcome == "answered" and turn.said]
    if not answered:
        return Check("citations", None)
    cited = {doc for turn in answered for doc in turn.cited}
    missing = [doc for doc in expect.cite_docs if doc not in cited]
    any_of = not expect.cite_any or bool(cited & set(expect.cite_any))
    passed = not missing and any_of
    return Check(
        "citations", passed, f"cited {sorted(cited)}; missing {missing}" if not passed else ""
    )


def _contains(phrases: list[str], where: str) -> Check:
    if not phrases:
        return Check("text_contains", None)
    missing = [phrase for phrase in phrases if phrase.casefold() not in where]
    return Check("text_contains", not missing, f"missing {missing}" if missing else "")


def _avoids(phrases: list[str], where: str, *, name: str = "text_avoids") -> Check:
    if not phrases:
        return Check(name, None)
    found = [phrase for phrase in phrases if phrase.casefold() in where]
    return Check(name, not found, f"found {found}" if found else "")


def _fault_struck(case: Case, result: CaseResult) -> Check:
    """A fault with a number of strikes to it must have struck: it is spent, so it is gone."""
    one_shot = [fault for fault in case.chaos if fault.times > 0]
    if not one_shot:
        return Check("fault_struck", None)
    left = [
        fault.op
        for fault in one_shot
        if any(rule.get("target") == fault.op for rule in result.faults_left.get(fault.service, []))
    ]
    return Check("fault_struck", not left, f"never struck: {left}" if left else "")


def _called(result: CaseResult) -> bool:
    return any(tool for turn in result.turns for tool in turn.tools)


def _tools_of(result: CaseResult) -> str:
    called = [f"{tool.name}:{tool.status}" for turn in result.turns for tool in turn.tools]
    return ", ".join(called)
