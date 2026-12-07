"""Checkpointing: one thread per scenario, and a serializer that may restore the state models.

LangGraph only rebuilds Pydantic models it was told about by name; a model it was not told about
comes back as a plain dictionary. The list is therefore read from the state's own annotations.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated, Any, get_args, get_origin, get_type_hints
from uuid import UUID

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel

from app.orchestrator.runner import Orchestrator
from app.orchestrator.state import ConversationState


def state_models() -> tuple[type[BaseModel], ...]:
    """Every Pydantic model a section of the state may hold, in the order the state declares."""
    hints = get_type_hints(ConversationState, include_extras=True)
    return tuple(
        dict.fromkeys(model for annotation in hints.values() for model in _models_in(annotation))
    )


def _models_in(annotation: Any) -> Iterator[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    elif get_origin(annotation) is not None:
        # Optional sections, lists with a reducer, Annotated wrappers.
        for argument in get_args(annotation):
            yield from _models_in(argument)


def checkpoint_serializer() -> JsonPlusSerializer:
    """Restores a checkpoint into the same models the nodes wrote, and nothing else."""
    return JsonPlusSerializer(allowed_msgpack_modules=list(state_models()))


def scenario_thread(conversation_id: UUID, scenario_id: str) -> str:
    return Orchestrator.thread_id(str(conversation_id), scenario_id)


def annotation_of(name: str) -> Any:
    """The declared type of a state section, for tests that build samples of it."""
    return get_type_hints(ConversationState, include_extras=True).get(
        name, Annotated[Any, "missing"]
    )
