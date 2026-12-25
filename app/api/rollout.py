"""The admin routes of the rollout: flags, versions, a rollback, the shadow, the index, chaos.

What the routes do is in `RolloutService`, without HTTP, as the work with a dialogue is in
`ChatService`. A refusal says why, in the one error shape of the API.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.chaos import Chaos, ChaosRequest
from app.api.dependencies import get_context
from app.api.errors import ApiError
from app.api.service import ADMIN
from app.context import AppContext
from app.rag.ingest import ingest_directory
from app.rag.versions import IndexVersionError, index_status
from app.rollout.flags import FlagError
from app.rollout.releases import Releases
from app.rollout.rollback import Rollback
from app.rollout.variants import STABLE, VariantsError

router = APIRouter(prefix="/admin", tags=["admin"])
Context = Annotated[AppContext, Depends(get_context)]

#: The knowledge base as it is in the repository.
KNOWLEDGE = Path(__file__).resolve().parents[2] / "data" / "knowledge"
#: How many replays the console is shown at once.
RUNS_SHOWN = 100


class RollbackRequest(BaseModel):
    target: Literal["prompts", "index", "variant"]
    to: str = Field(min_length=1, max_length=32)
    reason: str = Field(default="", max_length=500)


class RolloutService:
    def __init__(self, context: AppContext) -> None:
        self.context = context

    @property
    def releases(self) -> Releases:
        releases = self.context.releases
        if releases is None:
            raise ApiError(503, "not_built", "В этом процессе нет механизма выпусков.")
        return releases

    @property
    def chaos(self) -> Chaos:
        chaos = self.context.chaos
        if chaos is None:
            raise ApiError(503, "not_built", "В этом процессе нет доступа к сервисам.")
        return chaos

    # --- Flags, traffic, the journal ---

    async def state(self) -> dict[str, Any]:
        """The flags, the share of the traffic, what the canary saw last, and the journal."""
        flags = await self.releases.flags.all()
        candidate = flags.candidate
        live = flags.candidate_live
        canary = self.context.canary
        return {
            "flags": {
                "candidate": candidate.model_dump(mode="json"),
                "shadow": flags.shadow.model_dump(mode="json"),
                "prompts": flags.prompts,
            },
            "traffic": {
                "candidate": (
                    {"variant": candidate.variant, "pct": candidate.traffic_pct} if live else None
                ),
                "stable_pct": 100 - candidate.traffic_pct if live else 100,
            },
            "canary": canary.last.as_dict() if canary is not None and canary.last else None,
            "events": await self.context.store.rollout_events(),
        }

    async def set_flag(self, key: str, value: Mapping[str, Any]) -> dict[str, Any]:
        """Change a flag. What is sent goes over what the flag holds; the unsent keeps its value."""
        try:
            clean = await self.releases.set_flag(key, value, by=ADMIN)
        except FlagError as error:
            raise ApiError(422, "flag_refused", f"Изменение не применено: {error}") from error
        return {"key": key, "value": clean}

    # --- Versions ---

    async def versions(self) -> dict[str, Any]:
        """Every prompt with its versions and who pins it, the index, the variants."""
        releases = self.releases
        registry = self.context.prompts
        flags = await releases.flags.all()
        variants = {name: releases.variants.get(name) for name in releases.variants.names()}
        stable = variants[STABLE]
        assert stable is not None
        serving = await releases.of_name(STABLE)
        prompts = []
        for prompt_id in registry.ids():
            here = registry.versions(prompt_id)
            by_flag = flags.prompts.get(prompt_id)
            by_variant = stable.prompts.get(prompt_id)
            prompts.append(
                {
                    "id": prompt_id,
                    "versions": here,
                    "latest": here[-1],
                    # Where the stable variant runs it now: a pin, or else the latest.
                    "active": serving.prompts.get(prompt_id, here[-1]),
                    "pinned_by": (
                        "flag"
                        if by_flag is not None
                        else "variant"
                        if by_variant is not None
                        else None
                    ),
                    "pins": {
                        name: variant.prompts.get(prompt_id)
                        for name, variant in variants.items()
                        if variant is not None
                    },
                }
            )
        async with self.context.db.session() as session:
            index = await index_status(session)
        return {
            "prompts": prompts,
            "index": index,
            "variants": [
                {"name": name, **variant.model_dump()}
                for name, variant in variants.items()
                if variant is not None
            ],
        }

    # --- A rollback ---

    async def rollback(self, target: str, to: str, reason: str) -> dict[str, Any]:
        try:
            rolled = await Rollback(self.releases, by=ADMIN).run(target, to, reason=reason)
        except (FlagError, IndexVersionError, VariantsError) as error:
            raise ApiError(422, "rollback_refused", f"Откат не выполнен: {error}") from error
        return {
            "target": rolled.target,
            "to": rolled.to,
            "said": rolled.said,
            "moved": rolled.moved,
        }

    # --- The shadow ---

    async def shadow(self) -> dict[str, Any]:
        """The switch, the queue, what came of the replays, and the last of them."""
        flags = await self.releases.flags.all()
        runs = await self.context.store.shadow_runs(limit=RUNS_SHOWN)
        results = Counter(str(run["candidate"].get("result")) for run in runs)
        dimensions = Counter(str(key) for run in runs for key in run["diff"])
        return {
            "enabled": flags.shadow.enabled,
            "variant": flags.shadow.variant,
            "queue": await self.context.store.shadow_backlog(),
            "figures": {
                "runs": len(runs),
                "compared": results["compared"],
                "skipped": results["skipped"],
                "failed": results["failed"],
                "differing": sum(1 for run in runs if run["diff"]),
                "dimensions": dict(dimensions),
            },
            "runs": [_shadow_view(run, self.context.pricing.rub_per_usd) for run in runs],
        }

    # --- The knowledge base ---

    async def reindex(self) -> dict[str, Any]:
        """Read the knowledge base from the repository again, and index what changed."""
        async with self.context.db.session() as session:
            reports = await ingest_directory(session, KNOWLEDGE, self.context.embedder)
            index = await index_status(session)
        return {"documents": [asdict(report) for report in reports], "index": index}


def _shadow_view(run: Mapping[str, Any], rub_per_usd: float) -> dict[str, Any]:
    """A replay as the console reads it: where its cost differs, the two figures in roubles too.
    The record itself keeps dollars."""
    diff = run.get("diff") or {}
    cost = diff.get("cost")
    if not cost:
        return dict(run)
    return {
        **run,
        "diff": {
            **diff,
            "cost": {
                **cost,
                "live_rub": cost["live"] * rub_per_usd,
                "shadow_rub": cost["shadow"] * rub_per_usd,
            },
        },
    }


@router.get("/rollout")
async def rollout(context: Context) -> dict[str, Any]:
    return await RolloutService(context).state()


@router.put("/flags/{key}")
async def set_flag(key: str, payload: dict[str, Any], context: Context) -> dict[str, Any]:
    return await RolloutService(context).set_flag(key, payload)


@router.get("/versions")
async def versions(context: Context) -> dict[str, Any]:
    return await RolloutService(context).versions()


@router.post("/rollback")
async def rollback(payload: RollbackRequest, context: Context) -> dict[str, Any]:
    return await RolloutService(context).rollback(payload.target, payload.to, payload.reason)


@router.get("/shadow")
async def shadow(context: Context) -> dict[str, Any]:
    return await RolloutService(context).shadow()


@router.post("/rag/reindex")
async def reindex(context: Context) -> dict[str, Any]:
    return await RolloutService(context).reindex()


@router.get("/chaos")
async def chaos(context: Context) -> dict[str, Any]:
    return await RolloutService(context).chaos.state()


@router.put("/chaos")
async def set_chaos(payload: ChaosRequest, context: Context) -> dict[str, Any]:
    return await RolloutService(context).chaos.replace(payload.service, payload.rules)


@router.delete("/chaos/{service}")
async def clear_chaos(service: str, context: Context) -> dict[str, Any]:
    return await RolloutService(context).chaos.clear(service)
