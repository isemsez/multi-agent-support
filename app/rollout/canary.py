"""Canary: за кандидатом следят, пока он обслуживает, и откатывают его, когда он справляется хуже.

Время от времени последние ходы кандидата сравнивают с последними ходами стабильного
варианта, считая и те и другие с момента подъёма кандидата. Кандидата откатывают,
когда он хуже на разницу, которая ощутима для клиента и которую не объясняет случай.

Две защиты удерживают хорошего кандидата в работе. Доли не сравнивают, пока каждая сторона не
прогнала достаточно ходов. И разницу не ставят кандидату в вину, пока обе доли могли выпасть
из одной и той же удачи. На нескольких десятках ходов разрыв в десять процентных пунктов —
обычное дело. Взгляд здесь строже, чем одиночный тест: за внедрением следят много раз подряд.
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

#: Сколько ходов каждого варианта читает один взгляд.
WINDOW = 50
#: Как часто смотрят на трафик.
EVERY = timedelta(seconds=30)
#: Сколько ходов должна прогнать каждая сторона, прежде чем делать выводы.
MIN_SAMPLE = 20
#: Разрыв в доле ходов, в процентных пунктах, который ощутим для клиента.
MARGIN = Fraction(1, 10)
#: Вероятность столь большого разрыва, при которой взгляд ещё готов списать его на случай.
CHANCE = 0.01

#: Что считается для клиента: ответ на вопрос, выполненное действие.
SUCCESS = frozenset({"answered", "action_created"})
Verdict = Literal["serving", "few_turns", "rolled_back"]


@dataclass(frozen=True, slots=True)
class Figures:
    """Как вариант показал себя на своих последних ходах."""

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
    """Что показал один взгляд на трафик."""

    candidate: Figures
    stable: Figures
    verdict: Verdict
    #: Если кандидата откатили — почему, словами.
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
    """Насколько вероятно, что две доли разойдутся так
    далеко, если обе они — выборки из одной и той же удачи.

    По одному числу от каждой стороны; вероятность того,
    что разрыв на невыгодной стороне окажется не меньше.
    """
    if not better_of or not worse_of:
        return 1.0
    pooled = (better + worse) / (better_of + worse_of)
    spread = math.sqrt(pooled * (1 - pooled) * (1 / better_of + 1 / worse_of))
    if spread == 0:
        # Обе доли — «всё или ничего»: разрыв равен либо всему, либо ничему.
        return 0.0 if better / better_of != worse / worse_of else 1.0
    z = (better / better_of - worse / worse_of) / spread
    return 0.5 * math.erfc(z / math.sqrt(2))


def judge(candidate: Figures, stable: Figures) -> tuple[Verdict, str | None]:
    """Сказать по двум наборам цифр, может ли кандидат продолжать обслуживать.

    Если хуже на ощутимую разницу, которую не объясняет случай, — откат. Во всех остальных
    случаях кандидат продолжает обслуживать, включая кандидата, который справляется лучше.
    """
    if min(candidate.turns, stable.turns) < MIN_SAMPLE:
        return "few_turns", None
    # Доли как точные дроби: семнадцать из двадцати против пятнадцати из двадцати — это разрыв
    # ровно в десять процентных пунктов. Числа с плавающей точкой дали бы на волосок меньше.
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
    """Смотрит на трафик кандидата и откатывает его, когда он справляется хуже."""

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
        #: Последний взгляд — для тех, кто показывает состояние внедрения.
        self.last: Look | None = None

    async def check(self) -> Look | None:
        """Один взгляд. `None`, когда кандидата нет в работе."""
        flags = await self.releases.flags.all()
        if not flags.candidate_live or flags.candidate.raised_at is None:
            return None
        # Обе стороны считают с момента подъёма кандидата: трафик один и тот же.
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
        """Смотрит время от времени, пока не установлен `stop`. Неудачный
        взгляд стоит только строки в логе, за ним приходит следующий."""
        while not stop.is_set():
            try:
                await self.check()
            except Exception:
                log.exception("canary.failed")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=self.every.total_seconds())
