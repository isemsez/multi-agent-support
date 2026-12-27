"""Чекпоинты: один поток на сценарий и сериализатор, способный восстановить модели состояния.

LangGraph восстанавливает только те модели Pydantic, о которых ему
сказали по имени; модель, о которой не сказали, вернётся обычным
словарём. Поэтому список читается из аннотаций самого состояния.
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
    """Каждая модель Pydantic, которую может хранить
    раздел состояния, в порядке объявления в состоянии."""
    hints = get_type_hints(ConversationState, include_extras=True)
    return tuple(
        dict.fromkeys(model for annotation in hints.values() for model in _models_in(annotation))
    )


def _models_in(annotation: Any) -> Iterator[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    elif get_origin(annotation) is not None:
        # Необязательные разделы, списки с редьюсером, обёртки Annotated.
        for argument in get_args(annotation):
            yield from _models_in(argument)


def checkpoint_serializer() -> JsonPlusSerializer:
    """Восстанавливает чекпоинт в те же модели, которыми пользуются узлы, и ни в какие другие."""
    return JsonPlusSerializer(allowed_msgpack_modules=list(state_models()))


def scenario_thread(conversation_id: UUID, scenario_id: str) -> str:
    return Orchestrator.thread_id(str(conversation_id), scenario_id)


def annotation_of(name: str) -> Any:
    """Объявленный тип раздела состояния — для тестов, которые строят из него образцы."""
    return get_type_hints(ConversationState, include_extras=True).get(
        name, Annotated[Any, "missing"]
    )
