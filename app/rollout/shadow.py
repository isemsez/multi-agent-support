"""Shadow: a live turn, run again on another variant, where the customer sees nothing of it.

After a live turn the application puts what went into it in line (`ShadowQueue.offer`). The
worker (see `app.rollout.worker`) takes the turns one at a time, oldest first, and replays each
on the variant the flag `shadow` names: with tools in dry run, over a store that keeps nothing,
in threads of its own. What the two came to is compared, and every difference is written down.

The services are not asked the same question twice. A replay is answered from what they answered
the live turn (`ShadowTools`), for they move on while the turn waits in line: by the live
dialogue's own next action, among others.

A turn is compared only while the shadow dialogue waits where the live one did. After the first
difference the two are no longer the same dialogue, and the turns that follow are recorded as
skipped, not as differences.

The queue keeps the redacted text. A replay asks the models about what is stored, not about the
personal data the live turn saw.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Any, Literal
from uuid import UUID, uuid4

import structlog
from pydantic import BaseModel

from app.integrations.errors import ToolError
from app.integrations.tools import EligibilityInfo, OrderInfo, SupportTools, utc_now
from app.orchestrator.runner import Diverged, Orchestrator, StaleScenario
from app.orchestrator.state import Read, Release, TurnDone, TurnFigures
from app.rollout.flags import SHADOW, ReleaseFlags
from app.rollout.flags import Shadow as ShadowFlag
from app.state.db import Database
from app.state.models import Approval, Ticket
from app.state.repositories import Store, TurnRecord

log = structlog.get_logger(__name__)

#: A replay that cost this times the live turn cost more than the live turn.
COST_RATIO = 1.5
#: A replay that took this times as long, when it took this long at all. A turn that takes
#: milliseconds is not made slow by doubling.
LATENCY_RATIO = 2.0
SLOW_MS = 2000
REASON_LENGTH = 300


class SilentStore(Store):
    """The store of a replay: its reads see the live dialogue, its writes keep nothing.

    What a node writes in a live turn is here for the moment of the run and then gone: a replay
    leaves no turn in the statistics, no ticket, no approval among the operator's, no line in the
    audit trail. The database under it is read-only besides, so a write nobody planned for fails
    instead of landing.
    """

    keeps_writes = False

    def __init__(self, db: Database) -> None:
        super().__init__(db)
        #: The approvals the replays asked for. They exist for the run of their dialogue alone.
        self._asked: dict[UUID, Approval] = {}

    async def set_scenario(
        self,
        conversation_id: UUID,
        scenario_id: str | None,
        *,
        status: str | None = None,
    ) -> None:
        """The conversation keeps the scenario it has: none of this was its dialogue."""

    async def record_turn(self, record: TurnRecord) -> None:
        """No statistics of a turn nobody lived through, and no cost on the conversation."""

    async def create_ticket(
        self,
        conversation_id: UUID,
        *,
        scenario_id: str,
        reason: str,
        summary: dict[str, Any],
        transcript: str,
    ) -> Ticket:
        """A ticket for the run alone: nothing comes into the queue of the operator."""
        return Ticket(
            id=uuid4(),
            conversation_id=conversation_id,
            scenario_id=scenario_id,
            reason=reason,
            summary=summary,
            transcript=transcript,
        )

    async def create_approval(
        self,
        conversation_id: UUID,
        *,
        scenario_id: str,
        thread_id: str,
        action: dict[str, Any],
        expires_at: datetime,
    ) -> Approval:
        approval = Approval(
            id=uuid4(),
            conversation_id=conversation_id,
            scenario_id=scenario_id,
            thread_id=thread_id,
            action=action,
            expires_at=expires_at,
        )
        self._asked[approval.id] = approval
        return approval

    async def approval(self, approval_id: UUID) -> Approval | None:
        """Only what the replays asked for. A live approval is not theirs to read a decision of."""
        return self._asked.get(approval_id)

    async def add_approval_comment(self, approval_id: UUID, text: str) -> None:
        """No operator reads the shadow of a dialogue, so there is nobody to pass it to."""

    async def revoke_approval(
        self,
        approval_id: UUID,
        reason: str,
        *,
        status: Literal["revoked", "expired"] = "revoked",
    ) -> bool:
        approval = self._asked.get(approval_id)
        if approval is None or approval.status != "pending":
            return False
        approval.status = status
        approval.note = reason
        return True

    async def audit(
        self,
        event_type: str,
        *,
        conversation_id: UUID | None = None,
        scenario_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """The audit trail is of what was done, and nothing of a replay was."""

    def forget(self, now: datetime) -> None:
        """Let go of the approvals whose time ran out."""
        for approval_id, approval in list(self._asked.items()):
            if approval.expires_at <= now:
                del self._asked[approval_id]


class ShadowTools(SupportTools):
    """The tools of a replay: a read is answered from what the live turn was answered.

    The services move on while the turn waits in line. Asked directly, a replay would see
    another world, and the difference would be the world's doing, not the release's. A read the
    live turn did not make has no answer kept, and goes to the services as they are.
    """

    def __init__(self, orders_url: str, refunds_url: str, **options: Any) -> None:
        super().__init__(orders_url, refunds_url, dry_run=True, **options)
        self._answers: dict[tuple[str, tuple[tuple[str, Any], ...]], Read] = {}

    def answer_from(self, reads: Sequence[Read]) -> None:
        """The reads of the turn about to be replayed, with what each was answered."""
        self._answers = {_key(read.tool, read.args): read for read in reads}

    async def get_order(self, order_id: str, *, customer_id: str) -> OrderInfo:
        asked = {"order_id": order_id, "customer_id": customer_id}
        recorded = self._answers.get(_key("get_order", asked))
        if recorded is not None:
            return _again(recorded, OrderInfo)
        return await super().get_order(order_id, customer_id=customer_id)

    async def check_eligibility(
        self,
        order_id: str,
        *,
        customer_id: str,
        reason: str | None = None,
        amount: float | None = None,
    ) -> EligibilityInfo:
        asked = {
            "order_id": order_id,
            "customer_id": customer_id,
            "reason": reason,
            "amount": amount,
        }
        recorded = self._answers.get(_key("check_eligibility", asked))
        if recorded is not None:
            return _again(recorded, EligibilityInfo)
        return await super().check_eligibility(
            order_id, customer_id=customer_id, reason=reason, amount=amount
        )


#: A call, as a recording is indexed by it: the tool and its arguments by name, in a fixed order.
_Call = tuple[str, tuple[tuple[str, Any], ...]]


def _key(tool: str, asked: dict[str, Any]) -> _Call:
    return tool, tuple(sorted(asked.items()))


def _again(read: Read, model: type[BaseModel]) -> Any:
    """What the service answered the live turn: the value, or the error it got."""
    if read.error is not None:
        raise ToolError(**read.error)
    assert read.value is not None
    return model.model_validate(read.value)


def came_to(figures: TurnFigures) -> dict[str, Any]:
    """What a turn came to: its outcome, what it waits for and, for an escalation, why."""
    came: dict[str, Any] = {"outcome": figures.outcome}
    if figures.waiting is not None:
        came["waiting"] = figures.waiting
    if figures.outcome == "escalated":
        came["escalation_reason"] = figures.escalation_reason
    return came


def compare(live: TurnFigures, shadow: TurnFigures) -> dict[str, Any]:
    """Where the replay and the live turn differ, by dimension; empty when they agree.

    A dimension is a key only when it differs, so the record of a run says what there is to look
    at. `outcome` is what the turn came to: see `came_to`.
    """
    diff: dict[str, Any] = {}
    if live.intent != shadow.intent:
        diff["intent"] = {"live": live.intent, "shadow": shadow.intent}
    if came_to(live) != came_to(shadow):
        diff["outcome"] = {"live": came_to(live), "shadow": came_to(shadow)}
    cost = _times(live.cost_usd, shadow.cost_usd)
    if cost > COST_RATIO:
        diff["cost"] = {"live": live.cost_usd, "shadow": shadow.cost_usd, "times": _kept(cost)}
    latency = _times(live.latency_ms, shadow.latency_ms)
    if latency > LATENCY_RATIO and shadow.latency_ms >= SLOW_MS:
        diff["latency"] = {
            "live": live.latency_ms,
            "shadow": shadow.latency_ms,
            "times": _kept(latency),
        }
    return diff


def _times(before: float, after: float) -> float:
    """How many times `after` is of `before`. Nothing of nothing is the same; something of
    nothing is without measure, and differs."""
    if before <= 0:
        return 1.0 if after <= 0 else math.inf
    return round(after / before, 2)


def _kept(times: float) -> float | None:
    """A ratio as it can be stored: JSON has no infinity."""
    return times if math.isfinite(times) else None


class ShadowTurn(BaseModel):
    """What the replay of one live turn came to, or why it did not run."""

    result: Literal["compared", "skipped", "failed"]
    variant: str
    figures: TurnFigures | None = None
    reason: str | None = None


class ShadowQueue:
    """Puts finished live turns in line for the shadow worker."""

    def __init__(self, db: Database, flags: ReleaseFlags) -> None:
        self._db = db
        self._flags = flags

    async def offer(self, done: TurnDone) -> None:
        """Put the turn in line when the shadow is on and would run it on another variant."""
        shadow = ShadowFlag.model_validate(await self._flags.get(SHADOW))
        if not shadow.enabled or done.release.variant == shadow.variant:
            return
        await Store(self._db).enqueue_shadow(done)
        log.info(
            "shadow.queued",
            conversation_id=done.input.session.conversation_id,
            turn=done.input.turn.number,
            variant=shadow.variant,
        )


class Replay:
    """Runs queued turns on a release nobody serves, and keeps what it keeps within bounds."""

    def __init__(
        self,
        orchestrator: Orchestrator,
        tools: ShadowTools,
        *,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self.orchestrator = orchestrator
        self._tools = tools
        self._now = now
        #: The thread of every shadow dialogue that may be waiting for an answer, and when it
        #: was last run.
        self._waiting: dict[str, datetime] = {}

    async def run(self, done: TurnDone, release: Release) -> ShadowTurn:
        """Replay one live turn on the release. Whatever goes wrong is said in the result."""
        session = done.input.session
        conversation_id = UUID(session.conversation_id)
        thread = self.orchestrator.thread(conversation_id, session.scenario_id)
        self._waiting[thread] = self._now()
        # The services answer as they answered the live turn, whatever they would say by now.
        self._tools.answer_from(done.input.reads)
        try:
            events = [event async for event in self.orchestrator.replay(done, release=release)]
        except (Diverged, StaleScenario) as apart:
            # Not the release's doing: the dialogue is not the same one any more.
            return ShadowTurn(result="skipped", variant=release.variant, reason=str(apart))
        except Exception as error:
            log.exception(
                "shadow.failed",
                conversation_id=str(conversation_id),
                turn=done.input.turn.number,
                variant=release.variant,
            )
            return ShadowTurn(result="failed", variant=release.variant, reason=_reason(error))
        ended = [event.data for event in events if event.type == "done"]
        if not ended:
            return ShadowTurn(
                result="failed", variant=release.variant, reason="the turn ended without a result"
            )
        # The replay stops at its first question, as a live turn does, and waits there.
        return ShadowTurn(
            result="compared",
            variant=release.variant,
            figures=TurnFigures.model_validate(ended[-1]),
        )

    async def forget(self, *, idle_for: timedelta) -> int:
        """Forget the dialogues nobody has answered for this long. They are kept in memory,
        and a dialogue whose customer left is not coming back to it."""
        before = self._now() - idle_for
        gone = [thread for thread, used in self._waiting.items() if used < before]
        for thread in gone:
            await self.orchestrator.drop(thread)
        for thread in gone:
            del self._waiting[thread]
        store = self.orchestrator.rt.store
        if isinstance(store, SilentStore):
            store.forget(self._now())
        return len(gone)


class Spend:
    """What the replays have cost over the last hour. Their model calls are paid for like any
    other, and no turn of theirs is written that the budget of the service could count."""

    def __init__(self) -> None:
        self._spent: deque[tuple[datetime, float]] = deque()

    def add(self, cost_usd: float, *, at: datetime) -> None:
        if cost_usd > 0:
            self._spent.append((at, cost_usd))

    def since(self, moment: datetime) -> float:
        while self._spent and self._spent[0][0] < moment:
            self._spent.popleft()
        return sum(cost for _, cost in self._spent)


def _reason(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:REASON_LENGTH]
