"""What the cleanup says of a run: as much as was there, and how to make it go."""

from __future__ import annotations

from datetime import UTC, datetime

from scripts.cleanup import Erased, Taken, report

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
ERASED = Erased(
    dialogues=12,
    kept_for_tickets=1,
    content=Taken(
        messages=340,
        checkpoints=212,
        approvals=10,
        approvals_revoked=1,
        turn_stats=340,
    ),
)


def said(text: str) -> list[str]:
    """The lines as they read, without the padding that lines the numbers up."""
    return [" ".join(line.split()) for line in text.splitlines()]


def test_nothing_to_erase_is_one_line() -> None:
    assert said(report(Erased(), now=NOW, apply=False)) == [
        "As of 2026-12-11 12:00 UTC.",
        "Nothing to erase.",
    ]


def test_the_dry_run_names_what_would_go_and_how_to_make_it_go() -> None:
    assert said(report(ERASED, now=NOW, apply=False)) == [
        "As of 2026-12-11 12:00 UTC.",
        "Would erase:",
        "dialogues, 1 kept for their tickets 12",
        "messages 340",
        "checkpoints 212",
        "approvals 10",
        "approvals revoked while still pending 1",
        "turn statistics of those dialogues 340",
        "",
        "Dry run: nothing is erased. Run again with --apply to erase.",
    ]


def test_what_went_is_said_as_gone() -> None:
    assert said(report(ERASED, now=NOW, apply=True)) == [
        "As of 2026-12-11 12:00 UTC.",
        "Erased:",
        "dialogues, 1 kept for their tickets 12",
        "messages 340",
        "checkpoints 212",
        "approvals 10",
        "approvals revoked while still pending 1",
        "turn statistics of those dialogues 340",
    ]
