"""Index versions: one active version per document; rollback switches to the previous one."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.state.models import RagChunk, RagDocument, RagIndexVersion


class IndexVersionError(Exception):
    """The requested version operation is impossible; `code` names why."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


async def activate(session: AsyncSession, doc_id: str, version: str, *, by: str) -> None:
    """Make `version` the only active one. The partial unique index enforces "only one"."""
    target = await session.get(RagIndexVersion, (doc_id, version))
    if target is None:
        raise IndexVersionError("NOT_INDEXED", f"{doc_id} v{version} is not indexed")
    now = datetime.now(UTC)
    await session.execute(
        update(RagIndexVersion)
        .where(RagIndexVersion.doc_id == doc_id, RagIndexVersion.is_active.is_(True))
        .values(is_active=False)
    )
    await session.execute(
        update(RagIndexVersion)
        .where(RagIndexVersion.doc_id == doc_id, RagIndexVersion.version == version)
        .values(is_active=True, activated_at=now, activated_by=by)
    )
    await session.flush()


async def rollback(session: AsyncSession, doc_id: str, *, by: str) -> str:
    """Activate the version that was active before the current one. Returns its version."""
    rows = (
        (await session.execute(select(RagIndexVersion).where(RagIndexVersion.doc_id == doc_id)))
        .scalars()
        .all()
    )
    inactive = [row for row in rows if not row.is_active]
    if not inactive:
        raise IndexVersionError("NOTHING_TO_ROLL_BACK", f"{doc_id} has no other indexed version")

    def recency(row: RagIndexVersion) -> tuple[bool, datetime, tuple[int, ...]]:
        # Most recently active first; never-active versions last, newest number first.
        activated = row.activated_at or datetime.min.replace(tzinfo=UTC)
        number = tuple(int(part) for part in row.version.split(".") if part.isdigit())
        return (row.activated_at is not None, activated, number)

    previous = max(inactive, key=recency)
    await activate(session, doc_id, previous.version, by=by)
    return previous.version


async def index_status(session: AsyncSession) -> list[dict[str, Any]]:
    """One row per indexed version: active or not, chunk count, activation time and actor."""
    chunk_count = func.count(RagChunk.chunk_id).label("chunks")
    stmt = (
        select(
            RagIndexVersion.doc_id,
            RagDocument.title,
            RagIndexVersion.version,
            RagIndexVersion.is_active,
            RagIndexVersion.activated_at,
            RagIndexVersion.activated_by,
            chunk_count,
        )
        .join(RagDocument, RagDocument.doc_id == RagIndexVersion.doc_id)
        .outerjoin(
            RagChunk,
            (RagChunk.doc_id == RagIndexVersion.doc_id)
            & (RagChunk.version == RagIndexVersion.version),
        )
        .group_by(
            RagIndexVersion.doc_id,
            RagDocument.title,
            RagIndexVersion.version,
            RagIndexVersion.is_active,
            RagIndexVersion.activated_at,
            RagIndexVersion.activated_by,
        )
        .order_by(RagIndexVersion.doc_id, RagIndexVersion.version)
    )
    rows = (await session.execute(stmt)).all()
    return [dict(row._mapping) for row in rows]
