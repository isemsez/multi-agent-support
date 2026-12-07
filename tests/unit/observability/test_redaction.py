"""What may leave the process for a trace or a log line."""

from __future__ import annotations

from app.observability.redaction import LIST_LIMIT, TEXT_LIMIT, attribute, is_identifier, safe

#: A real id of a conversation: thirteen of its digits are joined by dashes, as on a card.
CONVERSATION = "77b18693-4538-4568-8f69-dd8120c4d676"


def test_personal_data_is_masked_wherever_it_sits() -> None:
    value = {
        "text": "Позвоните на +7 912 345-67-89 или anya@example.com",
        "items": [{"card": "4111 1111 1111 1111"}, 42],
        "flag": True,
    }

    cleaned = safe(value)

    assert cleaned == {
        "text": "Позвоните на [PHONE] или [EMAIL]",
        "items": [{"card": "[CARD]"}, 42],
        "flag": True,
    }


def test_long_text_is_cut_and_long_lists_are_cut() -> None:
    assert safe("x" * (TEXT_LIMIT + 10)) == "x" * TEXT_LIMIT
    assert safe(list(range(LIST_LIMIT + 10))) == list(range(LIST_LIMIT))
    assert safe(list(range(3))) == [0, 1, 2]


def test_an_identifier_is_never_mistaken_for_a_card_number() -> None:
    """Found live: a conversation id came out of the trace with its middle read as a card."""
    line = safe(
        {
            "conversation_id": CONVERSATION,
            "trace_id": "1234567890abcdef1234567890abcdef",
            "order_ids": ["ORD-1001"],
            "nested": {"request_id": "12345678-9012-3456-7890-123456789012"},
            "note": f"диалог {CONVERSATION}, карта 4111 1111 1111 1111",
        }
    )

    assert line == {
        "conversation_id": CONVERSATION,
        # Not in the shape of an identifier, and full of digits: only its key saves it.
        "trace_id": "1234567890abcdef1234567890abcdef",
        "order_ids": ["ORD-1001"],
        "nested": {"request_id": "12345678-9012-3456-7890-123456789012"},
        # In free text an identifier in its own shape stays, and a card next to it is masked.
        "note": f"диалог {CONVERSATION}, карта [CARD]",
    }


def test_which_keys_name_an_identifier() -> None:
    assert is_identifier("id")
    assert is_identifier("conversation_id")
    assert is_identifier("conversation.id")
    assert is_identifier("trace_ids")
    assert not is_identifier("card")
    assert not is_identifier("paid")
    assert not is_identifier("identity")


def test_an_attribute_takes_the_shapes_opentelemetry_accepts() -> None:
    assert attribute("note", {"phone": "8 800 555 35 35"}) == '{"phone": "[PHONE]"}'
    assert attribute("items", ["a", 1, None, True]) == ["a", 1, True]
    assert attribute("amount", 3.5) == 3.5
    assert attribute("missing", None) == "None"
    assert attribute("conversation.id", CONVERSATION) == CONVERSATION
