"""Which release a conversation runs on, and what changes that: flags, a rollback, the share."""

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
    """Where a dialogue falls among a hundred: 0 to 99, fixed by its id and nothing else."""
    return int.from_bytes(blake2b(str(conversation_id).encode(), digest_size=8).digest()) % 100


class Releases:
    """The release of every conversation, under the flags as they are now."""

    def __init__(self, variants: Variants, flags: ReleaseFlags, runtime: Runtime) -> None:
        self.variants = variants
        self.flags = flags
        self.runtime = runtime
        variants.check(runtime)

    async def for_new(self, conversation_id: UUID) -> str:
        """The variant a new dialogue is given: the candidate's where its share of the traffic
        falls to it, and the stable one everywhere else."""
        flags = await self.flags.all()
        if flags.candidate_live and share(conversation_id) < flags.candidate.traffic_pct:
            return flags.candidate.variant
        return STABLE

    async def of(self, conversation: Conversation) -> Release:
        """The release of the next turn of this conversation.

        The variant a dialogue was given stays with it while the candidate is in service. A
        variant that is no longer the candidate, or whose share is zero, is left from the next
        turn on: that is what a rollback does to the dialogues on it.
        """
        flags = await self.flags.all()
        name = conversation.variant
        if name != STABLE and not (flags.candidate_live and name == flags.candidate.variant):
            name = STABLE
        return self._release(name, flags)

    async def of_name(self, name: str) -> Release:
        """The release of a variant as the flags have it now. The shadow runs the one it names."""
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
        """Change a flag. Refused when the flags as they would be could not run a turn.

        `kind` and `event` go into the journal as given: a rollback says so there.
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
        """Roll the candidate back: no dialogue gets it from now on, and the dialogues on it
        run the stable variant from their next turn."""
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
        """Every variant the flags may give to a dialogue must be able to run a turn."""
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
            # A pinned version that is not in the repository any more is skipped, not obeyed:
            # one bad row must not take every dialogue down.
            versions = self.runtime.prompts
            prompts = {
                prompt_id: version
                for prompt_id, version in flags.prompts.items()
                if version in versions.versions(prompt_id)
            }
            if len(prompts) != len(flags.prompts):
                log.warning("prompts.unknown_version", pins=dict(flags.prompts))
        return self.variants.release(name, prompts=prompts)
