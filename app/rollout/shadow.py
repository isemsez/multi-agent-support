"""Тень: живой ход, который повторяют на другом варианте, — клиент не видит этого.

После живого хода приложение ставит его вход в очередь (`ShadowQueue.offer`). Воркер (см.
`app.rollout.worker`) берёт ходы по одному, старшие первыми, и делает повторный прогон каждого
на варианте, который называет флаг `shadow`. Инструменты при этом в dry-run, хранилище ничего не
хранит, потоки — свои собственные. Сравнивается, к чему пришли оба, и каждая разница записывается.

Сервисам не задают один и тот же вопрос дважды. Повторный прогон отвечает из
того, что они ответили живому ходу (`ShadowTools`). Пока ход ждёт в очереди,
сервисы уходят вперёд — например, живой диалог выполняет своё следующее действие.

Ход сравнивается, только пока теневой диалог ждёт там же, где живой. После первого расхождения
это уже не один диалог, и следующие ходы записываются как пропущенные, а не как расхождения.

В очереди хранится очищенный текст. Повторный прогон спрашивает модели о
том, что сохранено, а не о персональных данных, которые видел живой ход.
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

#: Повторный прогон, стоимость которого во столько раз выше
#: стоимости живого хода, считается дороже живого хода.
COST_RATIO = 1.5
#: Повторный прогон, который занял во столько раз больше времени, — если он вообще
#: занял столько. Ход, который занимает миллисекунды, от удвоения медленным не станет.
LATENCY_RATIO = 2.0
SLOW_MS = 2000
REASON_LENGTH = 300


class SilentStore(Store):
    """Хранилище повторного прогона: чтения видят живой диалог, записи ничего не сохраняют.

    То, что узел записывает в живой ход, живёт здесь только до конца прогона и
    исчезает. Повторный прогон не оставляет хода в статистике, тикета, одобрения
    у оператора, строки в аудите. База под ним к тому же только для чтения,
    поэтому запись, которую никто не планировал, падает с ошибкой, а не оседает.
    """

    keeps_writes = False

    def __init__(self, db: Database) -> None:
        super().__init__(db)
        #: Одобрения, которые запросили повторные прогоны. Они
        #: существуют только на время прогона своего диалога.
        self._asked: dict[UUID, Approval] = {}

    async def set_scenario(
        self,
        conversation_id: UUID,
        scenario_id: str | None,
        *,
        status: str | None = None,
    ) -> None:
        """Диалог сохраняет тот сценарий, что у него есть:
        ни одно из этих событий не касалось этого диалога."""

    async def record_turn(self, record: TurnRecord) -> None:
        """Никакой статистики о ходе, которого никто не прожил, и никакой стоимости на диалоге."""

    async def create_ticket(
        self,
        conversation_id: UUID,
        *,
        scenario_id: str,
        reason: str,
        summary: dict[str, Any],
        transcript: str,
    ) -> Ticket:
        """Тикет только для прогона: в очередь оператора ничего не попадает."""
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
        """Только то, что запросили повторные прогоны. Решение живого одобрения им читать нельзя."""
        return self._asked.get(approval_id)

    async def add_approval_comment(self, approval_id: UUID, text: str) -> None:
        """Оператор не читает тень диалога, поэтому комментарий передавать некому."""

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
        """Аудит — о том, что было сделано, а повторный прогон ничего не делал."""

    def forget(self, now: datetime) -> None:
        """Отпустить одобрения, у которых истёк срок."""
        for approval_id, approval in list(self._asked.items()):
            if approval.expires_at <= now:
                del self._asked[approval_id]


class ShadowTools(SupportTools):
    """Инструменты повторного прогона: на чтение отвечают тем, чем ответили живому ходу.

    Пока ход ждёт в очереди, сервисы уходят вперёд. При прямом вопросе повторный прогон
    увидел бы другой мир, и разница была бы из-за мира, а не из-за релиза. Чтение,
    которого живой ход не делал, сохранённого ответа не имеет и идёт в сервисы как есть.
    """

    def __init__(self, orders_url: str, refunds_url: str, **options: Any) -> None:
        super().__init__(orders_url, refunds_url, dry_run=True, **options)
        self._answers: dict[tuple[str, tuple[tuple[str, Any], ...]], Read] = {}

    def answer_from(self, reads: Sequence[Read]) -> None:
        """Чтения хода, который сейчас будет повторён, — с тем, чем ответили на каждое."""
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


#: Вызов, по которому индексируется запись: инструмент
#: и его аргументы по именам, в фиксированном порядке.
_Call = tuple[str, tuple[tuple[str, Any], ...]]


def _key(tool: str, asked: dict[str, Any]) -> _Call:
    return tool, tuple(sorted(asked.items()))


def _again(read: Read, model: type[BaseModel]) -> Any:
    """Что сервис ответил живому ходу: значение или ошибка, которую тот получил."""
    if read.error is not None:
        raise ToolError(**read.error)
    assert read.value is not None
    return model.model_validate(read.value)


def came_to(figures: TurnFigures) -> dict[str, Any]:
    """К чему пришёл ход: его исход, чего он ждёт и, для эскалации, почему."""
    came: dict[str, Any] = {"outcome": figures.outcome}
    if figures.waiting is not None:
        came["waiting"] = figures.waiting
    if figures.outcome == "escalated":
        came["escalation_reason"] = figures.escalation_reason
    return came


def compare(live: TurnFigures, shadow: TurnFigures) -> dict[str, Any]:
    """Где повторный прогон и живой ход расходятся, по измерениям; пусто, когда совпадают.

    Измерение попадает в ключи, только когда расходится, поэтому запись прогона
    говорит, на что смотреть. `outcome` — то, к чему пришёл ход: см. `came_to`.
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
    """Во сколько раз `after` больше `before`. Ноль к нулю считается равным. Если
    `before` — ноль, а `after` нет, отношение не измерить, и это считается различием."""
    if before <= 0:
        return 1.0 if after <= 0 else math.inf
    return round(after / before, 2)


def _kept(times: float) -> float | None:
    """Коэффициент в том виде, в каком его можно сохранить: в JSON нет бесконечности."""
    return times if math.isfinite(times) else None


class ShadowTurn(BaseModel):
    """К чему пришёл повторный прогон одного живого хода — или почему он не запустился."""

    result: Literal["compared", "skipped", "failed"]
    variant: str
    figures: TurnFigures | None = None
    reason: str | None = None


class ShadowQueue:
    """Ставит завершённые живые ходы в очередь для воркера тени."""

    def __init__(self, db: Database, flags: ReleaseFlags) -> None:
        self._db = db
        self._flags = flags

    async def offer(self, done: TurnDone) -> None:
        """Поставить ход в очередь, когда тень включена и повторила бы его на другом варианте."""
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
    """Делает повторные прогоны ходов из очереди на релизе,
    который никому не достаётся, и держит себя в рамках."""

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
        #: Поток каждого теневого диалога, который может ждать
        #: ответа, и когда его запускали в последний раз.
        self._waiting: dict[str, datetime] = {}

    async def run(self, done: TurnDone, release: Release) -> ShadowTurn:
        """Повторить один живой ход на этом релизе. Всё, что пошло не так, сказано в результате."""
        session = done.input.session
        conversation_id = UUID(session.conversation_id)
        thread = self.orchestrator.thread(conversation_id, session.scenario_id)
        self._waiting[thread] = self._now()
        # Сервисы отвечают так, как ответили живому ходу, как бы ни ответили сейчас.
        self._tools.answer_from(done.input.reads)
        try:
            events = [event async for event in self.orchestrator.replay(done, release=release)]
        except (Diverged, StaleScenario) as apart:
            # Вины релиза тут нет: диалог уже не тот же самый.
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
        # Повторный прогон останавливается на своём первом вопросе, как и живой ход, и ждёт там.
        return ShadowTurn(
            result="compared",
            variant=release.variant,
            figures=TurnFigures.model_validate(ended[-1]),
        )

    async def forget(self, *, idle_for: timedelta) -> int:
        """Забыть диалоги, на которых столько времени никто не отвечал. Они
        держатся в памяти, а клиент, покинувший диалог, к нему не вернётся."""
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
    """Во что обошлись повторные прогоны за последний час. Их вызовы моделей оплачиваются как
    любые другие, но ни один их ход не записывается так, чтобы его посчитал бюджет сервиса."""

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
