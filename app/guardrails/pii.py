"""Personal data in free text: detection for the logs, redaction before anything is written."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

PiiKind = Literal["phone", "email", "card", "passport"]

PLACEHOLDERS: dict[PiiKind, str] = {
    "phone": "[PHONE]",
    "email": "[EMAIL]",
    "card": "[CARD]",
    "passport": "[PASSPORT]",
}

# Russian mobile and city numbers: ten digits as 3-3-2-2, with a space, a dash or brackets in
# between, and an optional +7, 7 or 8 in front. Not inside a longer run of digits. The separators
# belong to the prefix: without one, the space before the number stays in place.
PHONE = re.compile(
    r"(?<![\d-])(?:(?:\+7|7|8)[-\s()]*)?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"
)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Thirteen to nineteen digits, as on a card, with single spaces or dashes in between.
CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
PASSPORT = re.compile(r"(?<!\d)\d{4} \d{6}(?!\d)")
# An identifier as it is written in text: eight, four, four, four and twelve hex digits. Thirteen
# of its digits may be joined by dashes and read as a card; a card is never this long, nor in
# groups of this shape. An identifier is not personal data: it is left out of the masking.
IDENTIFIER = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_KEEP = re.compile("\ue000(\\d+)\ue001")
#: Marks an identifier while the patterns run: characters no customer types and no pattern matches.
_BEGIN, _END = "\ue000", "\ue001"

_ORDER = tuple[PiiKind, re.Pattern[str]]
PATTERNS: list[_ORDER] = [
    ("card", CARD),
    ("passport", PASSPORT),
    ("email", EMAIL),
    ("phone", PHONE),
]


@dataclass(frozen=True, slots=True)
class Redaction:
    text: str
    #: Kinds that were found, each once, in a fixed order.
    found: tuple[PiiKind, ...]


def redact(text: str) -> Redaction:
    """Every phone, email, card and passport number becomes a placeholder. Identifiers stay."""
    shielded, kept = _shield(text)
    found: set[PiiKind] = set()
    for kind, pattern in PATTERNS:
        shielded, count = pattern.subn(PLACEHOLDERS[kind], shielded)
        if count:
            found.add(kind)
    return Redaction(
        _KEEP.sub(lambda match: kept[int(match.group(1))], shielded),
        tuple(kind for kind in PLACEHOLDERS if kind in found),
    )


def has_card_number(text: str) -> bool:
    """A Luhn-valid number of thirteen to nineteen digits: a card, not an order number."""
    shielded, _ = _shield(text)
    for match in CARD.finditer(shielded):
        digits = "".join(char for char in match.group(0) if char.isdigit())
        if luhn_valid(digits):
            return True
    return False


def _shield(text: str) -> tuple[str, list[str]]:
    """The text with every identifier put aside, and the identifiers in the order they came."""
    kept: list[str] = []

    def aside(match: re.Match[str]) -> str:
        kept.append(match.group())
        return f"{_BEGIN}{len(kept) - 1}{_END}"

    return IDENTIFIER.sub(aside, text), kept


def luhn_valid(digits: str) -> bool:
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        value = int(digit)
        if index % 2:
            value = value * 2 - 9 if value * 2 > 9 else value * 2
        total += value
    return total % 10 == 0
