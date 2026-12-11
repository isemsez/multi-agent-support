"""Canary: the candidate is watched while it serves, and rolled back when it does worse.

Every so often the last turns of the candidate are set against the last turns of the stable
variant, both counted from the moment the candidate was raised. The candidate is rolled back
when it does worse by a margin that matters, in a way that chance does not explain.

Two guards keep a good candidate in service. A share is not compared before each side has run
enough turns. And a gap is not held against the candidate while two shares that far apart could
have come from one and the same luck: with a few dozen turns a gap of ten points in a hundred is
ordinary. One look asks for more than a single test would, for a rollout is looked at many times.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from typing import Any, Literal

import structlog

from app.integrations.tools import utc_now
from app.rollout.releases import Releases
from app.rollout.variants import STABLE
from app.state.db import Database
from app.state.repositories import Store

log = structlog.get_logger(__name__)

#: How many turns of each variant one look reads.
WINDOW = 50
#: How often the traffic is looked at.
EVERY = timedelta(seconds=30)
#: Turns each side must have run before anything is concluded.
MIN_SAMPLE = 20
#: A gap in the share of turns, in points of a hundred, that matters to a customer.
MARGIN = Fraction(1, 10)
#: The probability of a gap this large that one look is willing to put down to chance.
CHANCE = 0.01

#: What counts for the customer: a question answered, an action done.
SUCCESS = frozenset({"answered", "action_created"})
Verdict = Literal["serving", "few_turns", "rolled_back"]


@dataclass(frozen=True, slots=True)
class Figures:
    """How one variant fared over its last turns."""

    variant: str
    turns: int = 0
    succeeded: int = 0
    escalated: int = 0

    @property
    def success(self) -> float:
        return self.succeeded / self.turns if self.turns else 0.0

    @property
    def escalations(self) -> float:
        return self.escalated / self.turns if self.turns else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "turns": self.turns,
            "success": round(self.success, 4),
            "escalations": round(self.escalations, 4),
        }


@dataclass(frozen=True, slots=True)
class Look:
    """What one look at the traffic said."""

    candidate: Figures
    stable: Figures
    verdict: Verdict
    #: Why the candidate was rolled back, in words, when it was.
    reason: str | None = None
    at: datetime | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "reason": self.reason,
            "at": self.at.isoformat() if self.at is not None else None,
            "candidate": self.candidate.as_dict(),
            "stable": self.stable.as_dict(),
        }


def figures(variant: str, outcomes: Sequence[str]) -> Figures:
    return Figures(
        variant=variant,
        turns=len(outcomes),
        succeeded=sum(outcome in SUCCESS for outcome in outcomes),
        escalated=sum(outcome == "escalated" for outcome in outcomes),
    )


def chance(better: int, better_of: int, worse: int, worse_of: int) -> float:
    """How likely two shares this far apart are if both are draws from one and the same luck.

    One count out of each; the probability of a gap at least this wide on the side that hurts.
    """
    if not better_of or not worse_of:
        return 1.0
    pooled = (better + worse) / (better_of + worse_of)
    spread = math.sqrt(pooled * (1 - pooled) * (1 / better_of + 1 / worse_of))
    if spread == 0:
        # Both all or nothing: the gap is either everything or nothing at all.
        return 0.0 if better / better_of != worse / worse_of else 1.0
    z = (better / better_of - worse / worse_of) / spread
    return 0.5 * math.erfc(z / math.sqrt(2))


def judge(candidate: Figures, stable: Figures) -> tuple[Verdict, str | None]:
    """Say of two sets of figures whether the candidate may go on serving.

    Worse by a margin that matters, in a way chance does not explain: rolled back. Anything
    else goes on serving, a candidate that does better included.
    """
    if min(candidate.turns, stable.turns) < MIN_SAMPLE:
        return "few_turns", None
    # Shares as exact fractions: seventeen of twenty against fifteen of twenty is a gap of
    # exactly ten points in a hundred, and floats would make it a hair less.
    lost = _share(stable.succeeded, stable.turns) - _share(candidate.succeeded, candidate.turns)
    if (
        lost >= MARGIN
        and chance(stable.succeeded, stable.turns, candidate.succeeded, candidate.turns) < CHANCE
    ):
        return (
            "rolled_back",
            f"success {candidate.success:.0%} against {stable.success:.0%} of the stable variant",
        )
    handed = _share(candidate.escalated, candidate.turns) - _share(stable.escalated, stable.turns)
    if (
        handed >= MARGIN
        and chance(candidate.escalated, candidate.turns, stable.escalated, stable.turns) < CHANCE
    ):
        return (
            "rolled_back",
            f"escalations {candidate.escalations:.0%} against {stable.escalations:.0%}"
            " of the stable variant",
        )
    return "serving", None


def _share(count: int, of: int) -> Fraction:
    return Fraction(count, of) if of else Fraction(0)


class Canary:
    """Looks at the traffic of the candidate, and rolls it back when it does worse."""

    def __init__(
        self,
        db: Database,
        releases: Releases,
        *,
        every: timedelta = EVERY,
        window: int = WINDOW,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self._db = db
        self.releases = releases
        self.every = every
        self.window = window
        self._now = now
        #: The last look, for whoever shows the state of the rollout.
        self.last: Look | None = None

    async def check(self) -> Look | None:
        """Look once. `None` when no candidate is in service."""
        flags = await self.releases.flags.all()
        if not flags.candidate_live or flags.candidate.raised_at is None:
            return None
        # Counted from the moment the candidate was raised, on both sides: the same traffic.
        since = flags.candidate.raised_at
        store = Store(self._db)
        name = flags.candidate.variant
        candidate = figures(
            name, await store.last_outcomes(variant=name, since=since, limit=self.window)
        )
        stable = figures(
            STABLE, await store.last_outcomes(variant=STABLE, since=since, limit=self.window)
        )
        verdict, reason = judge(candidate, stable)
        look = Look(candidate, stable, verdict, reason, self._now())
        self.last = look
        if verdict == "rolled_back":
            assert reason is not None
            await self.releases.stop_candidate(
                by="canary",
                reason=reason,
                event={"figures": {"candidate": candidate.as_dict(), "stable": stable.as_dict()}},
            )
        log.info(
            "canary.checked",
            verdict=verdict,
            reason=reason,
            candidate=candidate.as_dict(),
            stable=stable.as_dict(),
        )
        return look

    async def watch(self, stop: asyncio.Event) -> None:
        """Look every so often until `stop` is set. A look that fails costs its log line, and
        the next look follows."""
        while not stop.is_set():
            try:
                await self.check()
            except Exception:
                log.exception("canary.failed")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=self.every.total_seconds())
