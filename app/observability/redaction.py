"""What may leave the process for a trace or a log: personal data masked, long values cut."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from json import dumps
from typing import Any

from opentelemetry.util.types import AttributeValue

from app.guardrails.pii import redact

#: Characters of text that a trace or a log line carries at most.
TEXT_LIMIT = 2000
#: The same for what is read for its end too: a prompt with history, a stack trace.
LONG_TEXT_LIMIT = 4 * TEXT_LIMIT
#: Items of a list that a trace carries at most.
LIST_LIMIT = 50

_IDENTIFIER = re.compile(r"(?:^|[._])(?:id|ids)$")


def is_identifier(key: str) -> bool:
    """A key that names an identifier of the system: a conversation, a trace, a request.

    The digits and dashes of a UUID can read as a card number. An identifier is not personal
    data, and a line that cannot be found by its ids is a line that cannot be used.
    """
    return _IDENTIFIER.search(key) is not None


def safe(value: Any, limit: int = TEXT_LIMIT) -> Any:
    """The value with every string redacted and cut. The shape stays, so that a log reads well."""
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
    """A value as OpenTelemetry takes it: text, number or bool, or a list of those."""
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
