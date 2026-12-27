"""PII: что находится, как маскируется, что считается номером карты."""

from __future__ import annotations

import pytest

from app.guardrails.pii import has_card_number, luhn_valid, redact


@pytest.mark.parametrize(
    "text",
    [
        "+7 (900) 123-45-67",
        "8 900 123 45 67",
        "89001234567",
        "9001234567",
        "+7-495-123-45-67",
        "7 900 123 45 67",
    ],
)
def test_russian_phone_numbers_are_redacted(text: str) -> None:
    result = redact(f"Перезвоните на {text}, пожалуйста")

    assert result.text == "Перезвоните на [PHONE], пожалуйста"
    assert result.found == ("phone",)


@pytest.mark.parametrize(
    ("text", "placeholder", "kind"),
    [
        ("anya@example.com", "[EMAIL]", "email"),
        ("4515 123456", "[PASSPORT]", "passport"),
        ("4242 4242 4242 4242", "[CARD]", "card"),
        ("4242424242424242", "[CARD]", "card"),
        ("4242-4242-4242-4242", "[CARD]", "card"),
    ],
)
def test_other_personal_data_is_replaced(text: str, placeholder: str, kind: str) -> None:
    result = redact(f"Мой {text} тут")

    assert result.text == f"Мой {placeholder} тут"
    assert result.found == (kind,)


def test_every_kind_in_one_text_and_the_order_of_the_findings() -> None:
    result = redact(
        "anna@mail.ru, +7 900 123-45-67, паспорт 4515 123456, карта 4242 4242 4242 4242"
    )

    assert result.text == "[EMAIL], [PHONE], паспорт [PASSPORT], карта [CARD]"
    assert result.found == ("phone", "email", "card", "passport")


@pytest.mark.parametrize(
    "text",
    [
        "Где заказ ORD-1001?",
        "Заказ 1001 доставлен",
        "Сумма 83 990 руб.",
        "12:30:45",
        "В 2026 году",
        "1234 5678",
        "Отмените заказ № 1001",
    ],
)
def test_ordinary_numbers_are_left_alone(text: str) -> None:
    assert redact(text).text == text
    assert redact(text).found == ()


def test_a_card_number_is_a_luhn_valid_run_of_thirteen_to_nineteen_digits() -> None:
    assert has_card_number("оплата картой 4242424242424242") is True
    assert has_card_number("4242 4242 4242 4242") is True
    # Длина та же, контрольная сумма неверна: это не карта.
    assert has_card_number("4242424242424241") is False
    assert has_card_number("ORD-1001") is False
    assert has_card_number("123456789012") is False
    assert has_card_number("12345678901234567890") is False


def test_luhn() -> None:
    assert luhn_valid("4242424242424242") is True
    assert luhn_valid("4242424242424241") is False
    # Короче любого номера карты, при любой контрольной сумме.
    assert luhn_valid("424242424242") is False


def test_an_identifier_is_not_read_as_a_card_number() -> None:
    """Идентификатор диалога не читается как номер
    карты: с замаскированной серединой его не найти."""
    # Тринадцать цифр этого идентификатора соединены дефисами, как цифры карты.
    conversation = "77b18693-4538-4568-8f69-dd8120c4d676"
    other = "12345678-9012-3456-7890-123456789012"

    result = redact(f"Диалог {conversation} и {other}: карта 4111 1111 1111 1111")

    assert result.text == f"Диалог {conversation} и {other}: карта [CARD]"
    assert result.found == ("card",)
    # Идентификатор не выдаёт себя в сообщении так, как выдался бы номер карты.
    assert has_card_number(f"Мой запрос {conversation}") is False
    assert has_card_number("4111 1111 1111 1111") is True
