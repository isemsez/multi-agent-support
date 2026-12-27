"""На каком релизе работает диалог и что это меняет: флаги, откат, доля."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import blake2b
from typing import Any
from uuid import UUID

import structlog

from app.orchestrator.runtime import ReleaseError, Runtime
from app.orchestrator.state import Release
from app.rollout.flags import CANDIDATE, FlagError, Flags, ReleaseFlags
from app.rollout.variants import STABLE, Variants
from app.state.models import Conversation

log = structlog.get_logger(__name__)


def share(conversation_id: UUID) -> int:
    """Какое место диалог занимает среди сотни: от 0 до 99,
    определяется только его идентификатором и ничем больше."""
    return int.from_bytes(blake2b(str(conversation_id).encode(), digest_size=8).digest()) % 100


class Releases:
    """Релиз каждого диалога при текущих флагах."""

    def __init__(self, variants: Variants, flags: ReleaseFlags, runtime: Runtime) -> None:
        self.variants = variants
        self.flags = flags
        self.runtime = runtime
        variants.check(runtime)

    async def for_new(self, conversation_id: UUID) -> str:
        """Вариант, который получает новый диалог: кандидат — там, куда приходится
        его доля трафика, стабильный вариант — во всех остальных местах."""
        flags = await self.flags.all()
        if flags.candidate_live and share(conversation_id) < flags.candidate.traffic_pct:
            return flags.candidate.variant
        return STABLE

    async def of(self, conversation: Conversation) -> Release:
        """Релиз следующего хода этого диалога.

        Назначенный диалогу вариант остаётся с ним, пока кандидат в работе. Со
        следующего хода диалог уходит с варианта, который больше не кандидат
        или у которого доля ноль: именно так откат действует на диалоги на нём.
        """
        flags = await self.flags.all()
        name = conversation.variant
        if name != STABLE and not (flags.candidate_live and name == flags.candidate.variant):
            name = STABLE
        return self._release(name, flags)

    async def of_name(self, name: str) -> Release:
        """Релиз варианта в том виде, как его задают флаги сейчас.
        Тень делает прогоны на том варианте, который она называет."""
        return self._release(name, await self.flags.all())

    async def set_flag(
        self,
        key: str,
        value: Mapping[str, Any],
        *,
        by: str,
        kind: str = "flag_set",
        event: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Изменить флаг. Отказ, если при новых флагах какой-то вариант не сможет провести ход.

        `kind` и `event` попадают в журнал в том виде,
        в каком их передали: откат так и помечает себя.
        """
        current = await self.flags.all()
        clean = self.flags.clean(key, value, current=current)
        self.check(current.changed(key, clean))
        await self.flags.set(key, clean, by=by, kind=kind, event=event)
        log.info("flag.set", flag=key, value=clean, by=by, kind=kind)
        return clean

    async def stop_candidate(
        self, *, by: str, reason: str, event: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Откатить кандидата: с этого момента его не получает ни один диалог, а
        диалоги на нём работают на стабильном варианте со своего следующего хода."""
        current = await self.flags.all()
        if current.candidate.traffic_pct == 0:
            return current.candidate.model_dump(mode="json")
        clean = {**current.candidate.model_dump(mode="json"), "traffic_pct": 0, "raised_at": None}
        await self.flags.set(
            CANDIDATE,
            clean,
            by=by,
            kind="rollback",
            event={"target": "variant", "reason": reason, **(event or {})},
        )
        log.warning("rollout.rolled_back", target="variant", reason=reason, by=by)
        return clean

    def check(self, flags: Flags) -> None:
        """Каждый вариант, который флаги могут дать диалогу, должен уметь провести ход."""
        names = {STABLE, flags.candidate.variant, flags.shadow.variant}
        for name in sorted(names):
            try:
                self.runtime.agents(self.variants.release(name))
            except ReleaseError as error:
                raise FlagError(str(error)) from error
        unknown = [
            f"{prompt_id} v{version}"
            for prompt_id, version in flags.prompts.items()
            if version not in self.runtime.prompts.versions(prompt_id)
        ]
        if unknown:
            raise FlagError(f"prompts: no such version: {unknown}")

    def _release(self, name: str, flags: Flags) -> Release:
        prompts = None
        if name == STABLE:
            # Закреплённая версия, которой больше нет в репозитории, пропускается,
            # а не исполняется: одна плохая строка не должна ронять все диалоги.
            versions = self.runtime.prompts
            prompts = {
                prompt_id: version
                for prompt_id, version in flags.prompts.items()
                if version in versions.versions(prompt_id)
            }
            if len(prompts) != len(flags.prompts):
                log.warning("prompts.unknown_version", pins=dict(flags.prompts))
        return self.variants.release(name, prompts=prompts)
