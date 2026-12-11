"""One command takes a release back: its prompts, its index of the knowledge base, its variant.

It works against the database whether the application runs or not: the flags are what every
process reads, and a change reaches each of them through the cache in seconds. Each rollback is
written into the journal, with who asked for it and why.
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

#: What a rollback may take back.
TARGETS = ("prompts", "index", "variant")
#: For the index: not a version but the one before the version in service.
PREVIOUS = "previous"


@dataclass(frozen=True, slots=True)
class Rolled:
    """What a rollback did."""

    target: str
    to: str
    #: What was done, in a line.
    said: str
    #: For the index: each document that changed the version it is served from.
    moved: list[tuple[str, str]] = field(default_factory=list)


class Rollback:
    """Takes a release back, whichever part of it.

    Through the releases of a running process, or of one built for the occasion: either way
    nothing is written that could not run a turn.
    """

    def __init__(self, releases: Releases, *, by: str) -> None:
        self.releases = releases
        self._by = by

    async def run(self, target: str, to: str, *, reason: str = "") -> Rolled:
        """Take `target` back to `to`. Refused, with the reason, where there is no such thing."""
        if target == "variant":
            return await self.variant(to=to, reason=reason)
        if target == "prompts":
            return await self.prompts(to=to, reason=reason)
        if target == "index":
            return await self.index(to=to, reason=reason)
        raise FlagError(f"no target {target!r}; there are: {', '.join(TARGETS)}")

    async def variant(self, *, to: str, reason: str) -> Rolled:
        """Take the candidate out of service. What is left is the stable variant."""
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
        """Run every prompt at the version `to`.

        A prompt that has no such version runs at the version its variant names.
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
        """Serve the knowledge base from the version `to` again, in every document that has it.

        With `previous`, each document goes back to the version before the one in service.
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
