"""Одна команда откатывает релиз: его промпты, его индекс базы знаний, его вариант.

Работает с базой данных независимо от того, запущено приложение или нет. Флаги
читает каждый процесс, и изменение доходит до каждого через кэш за секунды.
Каждый откат попадает в журнал — с тем, кто его попросил, и с причиной.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.rag.versions import activate, index_status
from app.rag.versions import rollback as rollback_document
from app.rollout.flags import PROMPTS, FlagError
from app.rollout.releases import Releases
from app.rollout.variants import STABLE
from app.state.repositories import Store

#: Что откат может вернуть назад.
TARGETS = ("prompts", "index", "variant")
#: Для индекса: не версия, а та, что предшествует обслуживающей.
PREVIOUS = "previous"


@dataclass(frozen=True, slots=True)
class Rolled:
    """Что сделал откат."""

    target: str
    to: str
    #: Что было сделано — одной строкой.
    said: str
    #: Для индекса: каждый документ, у которого сменилась версия, из которой его отдают.
    moved: list[tuple[str, str]] = field(default_factory=list)


class Rollback:
    """Откатывает релиз, любую его часть.

    Через релизы работающего процесса или собранного на ходу: и
    так и так не запишется ничего, что не смогло бы провести ход.
    """

    def __init__(self, releases: Releases, *, by: str) -> None:
        self.releases = releases
        self._by = by

    async def run(self, target: str, to: str, *, reason: str = "") -> Rolled:
        """Вернуть `target` к `to`. Отказ с причиной, если такого не существует."""
        if target == "variant":
            return await self.variant(to=to, reason=reason)
        if target == "prompts":
            return await self.prompts(to=to, reason=reason)
        if target == "index":
            return await self.index(to=to, reason=reason)
        raise FlagError(f"no target {target!r}; there are: {', '.join(TARGETS)}")

    async def variant(self, *, to: str, reason: str) -> Rolled:
        """Снять кандидата с работы. Остаётся стабильный вариант."""
        if to != STABLE:
            raise FlagError(f"a rollback of the variant goes to {STABLE}, not to {to!r}")
        before = await self.releases.flags.all()
        await self.releases.stop_candidate(
            by=self._by, reason=reason or "rolled back", event={"to": STABLE}
        )
        if not before.candidate_live:
            return Rolled("variant", to, said="no candidate was in service: nothing to roll back")
        return Rolled(
            "variant",
            to,
            said=(
                f"{before.candidate.variant} is out of service:"
                f" its dialogues run {STABLE} from their next turn"
            ),
        )

    async def prompts(self, *, to: str, reason: str) -> Rolled:
        """Запустить все промпты на версии `to`.

        Промпт, у которого такой версии нет, работает на версии, которую называет его вариант.
        """
        version = _number(to, what="a rollback of the prompts goes to a version")
        registry = self.releases.runtime.prompts
        pins = {
            prompt_id: (version if version in registry.versions(prompt_id) else None)
            for prompt_id in registry.ids()
        }
        if version not in pins.values():
            raise FlagError(f"no prompt has a version {version}")
        await self.releases.set_flag(
            PROMPTS,
            pins,
            by=self._by,
            kind="rollback",
            event={"target": "prompts", "version": version, "reason": reason},
        )
        pinned = sum(pin is not None for pin in pins.values())
        return Rolled("prompts", to, said=f"{pinned} prompts run at version {version}")

    async def index(self, *, to: str, reason: str) -> Rolled:
        """Снова отдавать базу знаний из версии `to` — в каждом документе, где она есть.

        С `previous` каждый документ возвращается к версии перед обслуживающей.
        """
        wanted = str(int(to)) if to.isdigit() else to
        store = Store(self.releases.runtime.db)
        moved: list[tuple[str, str]] = []
        async with self.releases.runtime.db.session() as session:
            status = await index_status(session)
            documents: dict[str, dict[str, Any]] = {}
            for row in status:
                documents.setdefault(str(row["doc_id"]), {})[str(row["version"])] = row
            if to != PREVIOUS and not any(wanted in versions for versions in documents.values()):
                raise FlagError(f"no document of the knowledge base has a version {wanted}")
            for doc_id, versions in documents.items():
                if to == PREVIOUS:
                    if len(versions) == 1:
                        continue
                    version = await rollback_document(session, doc_id, by=self._by)
                else:
                    if wanted not in versions or versions[wanted]["is_active"]:
                        continue
                    await activate(session, doc_id, wanted, by=self._by)
                    version = wanted
                moved.append((doc_id, version))
            await session.commit()
        where = "the version before the one in service" if to == PREVIOUS else f"version {wanted}"
        if not moved:
            return Rolled(
                "index",
                to,
                said=(
                    "nothing to roll back: every document serves its only version"
                    if to == PREVIOUS
                    else f"nothing to roll back: every document that has {where} is served from it"
                ),
            )
        await store.journal(
            "rollback",
            {"target": "index", "to": to, "documents": len(moved), "reason": reason},
            by=self._by,
        )
        plural = len(moved) != 1
        return Rolled(
            "index",
            to,
            said=(
                f"{len(moved)} document{'s' if plural else ''} of the knowledge base"
                f" {'are' if plural else 'is'} served from {where} again"
            ),
            moved=moved,
        )


def _number(to: str, *, what: str) -> int:
    try:
        return int(to)
    except ValueError:
        raise FlagError(f"{what}, not {to!r}") from None
