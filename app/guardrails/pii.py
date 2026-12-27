"""Персональные данные в свободном тексте: обнаружение для логов, маскирование до любой записи."""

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

# Российские мобильные и городские номера: десять цифр в порядке 3-3-2-2, между группами пробел,
# дефис или скобки, впереди необязательные +7, 7 или 8. Не внутри более длинной последовательности
# цифр. Разделители входят в префикс: без него пробел перед номером остаётся на месте.
PHONE = re.compile(
    r"(?<![\d-])(?:(?:\+7|7|8)[-\s()]*)?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"
)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# От тринадцати до девятнадцати цифр, как на карте, с одиночными пробелами или дефисами между ними.
CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
PASSPORT = re.compile(r"(?<!\d)\d{4} \d{6}(?!\d)")
# Идентификатор в том виде, как его пишут в тексте: восемь, четыре, четыре, четыре
# и двенадцать шестнадцатеричных цифр. Тринадцать его цифр могут соединиться
# дефисами и сойти за карту; карта никогда не бывает такой длинной и не делится на
# группы такой формы. Идентификатор — не персональные данные: он не маскируется.
IDENTIFIER = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_KEEP = re.compile("\ue000(\\d+)\ue001")
#: Помечает идентификатор, пока работают шаблоны: символы, которых
#: не вводит ни один клиент и которые не ловит ни один шаблон.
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
    #: Найденные виды, каждый по одному разу, в фиксированном порядке.
    found: tuple[PiiKind, ...]


def redact(text: str) -> Redaction:
    """Телефон, почта, номер карты и паспорта заменяются маской. Идентификаторы остаются."""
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
    """Число от тринадцати до девятнадцати цифр,
    проходящее проверку Луна: карта, а не номер заказа."""
    shielded, _ = _shield(text)
    for match in CARD.finditer(shielded):
        digits = "".join(char for char in match.group(0) if char.isdigit())
        if luhn_valid(digits):
            return True
    return False


def _shield(text: str) -> tuple[str, list[str]]:
    """Текст, из которого убраны все идентификаторы, и сами идентификаторы в порядке появления."""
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
