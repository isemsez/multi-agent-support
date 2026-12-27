"""Что может покинуть процесс и попасть в трейс или лог:
персональные данные маскируются, длинные значения обрезаются."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from json import dumps
from typing import Any

from opentelemetry.util.types import AttributeValue

from app.guardrails.pii import redact

#: Максимум символов текста, который несёт трейс или строка лога.
TEXT_LIMIT = 2000
#: То же для текста, который читают и с конца: промпт с историей, трейсбек.
LONG_TEXT_LIMIT = 4 * TEXT_LIMIT
#: Максимум элементов списка, который несёт трейс.
LIST_LIMIT = 50

_IDENTIFIER = re.compile(r"(?:^|[._])(?:id|ids)$")


def is_identifier(key: str) -> bool:
    """Ключ, который называет идентификатор в системе: диалога, трейса, запроса.

    Цифры и дефисы UUID можно прочитать как номер карты. Идентификатор — не персональные
    данные: строку, которую нельзя найти по её идентификаторам, нельзя и использовать.
    """
    return _IDENTIFIER.search(key) is not None


def safe(value: Any, limit: int = TEXT_LIMIT) -> Any:
    """Значение, в котором каждая строка очищена от персональных
    данных и обрезана. Структура сохраняется, чтобы лог хорошо читался."""
    if isinstance(value, str):
        return redact(value).text[:limit]
    if isinstance(value, Mapping):
        return {
            str(key): item if is_identifier(str(key)) else safe(item, limit)
            for key, item in list(value.items())[:LIST_LIMIT]
        }
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return [safe(item, limit) for item in list(value)[:LIST_LIMIT]]
    return value


def attribute(key: str, value: Any, limit: int = TEXT_LIMIT) -> AttributeValue:
    """Значение в том виде, какой принимает OpenTelemetry:
    текст, число или bool, либо список таких."""
    if is_identifier(key):
        return str(value) if not isinstance(value, bool | int | float | str) else value
    if isinstance(value, Mapping):
        return dumps(safe(value, limit), ensure_ascii=False, default=str)[: 4 * limit]
    cleaned = safe(value, limit)
    if isinstance(cleaned, bool | int | float | str):
        return cleaned
    if isinstance(cleaned, list):
        return [item for item in cleaned if isinstance(item, bool | int | float | str)]
    return str(cleaned)
