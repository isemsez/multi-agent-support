"""Один формат строки лога для всего, что процесс
пишет, с замаскированными персональными данными."""

from __future__ import annotations

import logging

import structlog
from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags
from structlog.contextvars import bind_contextvars, clear_contextvars

from app.observability.logging import configure_logging
from tests.conftest import LogLines

PHONE = "+7 912 345-67-89"


def test_a_line_says_what_happened_and_to_which_turn(logged: LogLines) -> None:
    bind_contextvars(conversation_id="c-1", turn=3)
    try:
        structlog.get_logger("app.test").info(
            "node.finished", node="classify", note=f"телефон {PHONE}", latency_ms=42
        )
    finally:
        clear_contextvars()

    (line,) = logged.read()

    assert line["event"] == "node.finished"
    assert line["level"] == "info"
    assert line["conversation_id"] == "c-1"
    assert line["turn"] == 3
    assert line["node"] == "classify"
    assert line["latency_ms"] == 42
    # Значение маскируется на выходе, откуда бы оно ни пришло.
    assert line["note"] == "телефон [PHONE]"
    assert str(line["timestamp"]).endswith("Z")


def test_lines_below_the_level_are_not_written(logged: LogLines) -> None:
    configure_logging("WARNING")

    structlog.get_logger("app.test").info("node.finished", node="classify")
    structlog.get_logger("app.test").warning("tool.failed", tool="get_order")

    (line,) = logged.read()
    assert line["event"] == "tool.failed"


def test_a_library_logging_the_standard_way_gets_the_same_line(logged: LogLines) -> None:
    logging.getLogger("uvicorn.error").warning("Redis at %s is away, call %s", "redis://db", PHONE)

    (line,) = logged.read()
    assert line["event"] == "Redis at redis://db is away, call [PHONE]"
    assert line["level"] == "warning"


def test_a_traceback_is_written_once_masked(logged: LogLines) -> None:
    try:
        raise ValueError("пиши на anya@example.com")
    except ValueError:
        structlog.get_logger("app.test").exception("turn.failed")

    (line,) = logged.read()
    assert line["event"] == "turn.failed"
    assert line["level"] == "error"
    assert "Traceback (most recent call last)" in str(line["exception"])
    assert "ValueError: пиши на [EMAIL]" in str(line["exception"])
    assert "exc_info" not in line
    assert logged.read() == []


def test_the_line_names_its_trace_and_keeps_the_identifier_whole(logged: LogLines) -> None:
    """Две длинные последовательности цифр читались бы как
    номер телефона: идентификатор никогда не маскируется."""
    # Идентификатор трейса в виде числа: это то, что хранит контекст спана.
    digits = "1234567890abcdef1234567890abcdef"
    context = SpanContext(
        trace_id=int(digits, 16), span_id=1, is_remote=False, trace_flags=TraceFlags(1)
    )

    with trace.use_span(NonRecordingSpan(context)):
        structlog.get_logger("app.test").info("node.finished", node="classify")

    (line,) = logged.read()
    assert line["trace_id"] == digits


def test_the_console_format_is_for_a_person_reading_a_terminal(logged: LogLines) -> None:
    configure_logging("INFO", console=True)

    structlog.get_logger("app.test").info("turn.finished", outcome="answered", note=PHONE)

    out = logged.text()
    assert "turn.finished" in out
    assert "outcome=answered" in out
    assert "[PHONE]" in out
    assert "{" not in out
