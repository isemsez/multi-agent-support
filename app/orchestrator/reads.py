"""What the services answered the read-only calls of a turn, kept so that the turn can be run again.

The services move on while a turn waits in line for its replay: the action of the next turn may
be executed by then. A replay that asked them would see another world. It is answered from what
the live turn was answered instead, and a difference is the release's doing, not the world's.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel

from app.integrations.errors import ToolError
from app.orchestrator.state import Read

#: The calls that only read. An action is never answered from a recording: in a replay it is
#: not executed at all, and the tools say what it would have done.
READS = frozenset({"get_order", "check_eligibility"})

_current: ContextVar[list[Read] | None] = ContextVar("service_reads", default=None)


@contextmanager
def record_reads() -> Iterator[list[Read]]:
    """Collect what the read-only calls made inside the block are answered."""
    reads: list[Read] = []
    token = _current.set(reads)
    try:
        yield reads
    finally:
        _current.reset(token)


def note_read(
    tool: str, args: dict[str, Any], value: Any = None, error: ToolError | None = None
) -> None:
    """Keep the answer of a read-only call, for the turn that is being recorded."""
    reads = _current.get()
    if reads is None or tool not in READS:
        return
    reads.append(
        Read(
            tool=tool,
            args=args,
            value=None if error is not None else _kept(value),
            error=error.to_dict() if error is not None else None,
        )
    )


def _kept(value: Any) -> dict[str, Any] | None:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return None
