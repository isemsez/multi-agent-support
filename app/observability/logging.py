"""structlog over the standard library: one line per event, personal data masked, no message text.

Everything the process logs goes through one formatter, uvicorn and the libraries included, so
that a log collector sees one shape.
"""

from __future__ import annotations

import logging
import sys
import traceback
from typing import Any, TextIO

import structlog
from opentelemetry import trace as otel_trace
from structlog.typing import EventDict

from app.observability.redaction import LONG_TEXT_LIMIT, is_identifier, redact, safe


class Stdout(logging.StreamHandler[TextIO]):
    """Writes to the stdout of the moment, not to the one there was when it was made.

    A supervisor, and a test runner, may replace the stream while the process runs. A handler
    bound to the old one writes into a closed file, and nothing says so.
    """

    @property
    def stream(self) -> TextIO:
        return sys.stdout

    @stream.setter
    def stream(self, _: TextIO) -> None:
        pass


def configure_logging(level: str, *, console: bool = False) -> None:
    """JSON on stdout by default; `console` gives the same fields in a form a person can skim."""
    shared: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.ExtraAdder(),
        _trace_identifier,
        _without_personal_data,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]
    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )
    # Colour only a terminal: a pipe or a file — a test runner's capture, a log read later — gets
    # the plain line (on Linux and macOS the codes stayed in it; on Windows they were stripped).
    renderer: Any = (
        structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())
        if console
        else structlog.processors.JSONRenderer(ensure_ascii=False)
    )
    handler = Stdout()
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared,
            processors=[
                _exception_text,
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                renderer,
            ],
        )
    )
    root = logging.getLogger()
    for old in list(root.handlers):
        root.removeHandler(old)
    root.addHandler(handler)
    root.setLevel(level.upper())


def _trace_identifier(logger: Any, method_name: str, event_dict: EventDict) -> EventDict:
    """The trace a line belongs to, when the code runs inside one: found from a span."""
    context = otel_trace.get_current_span().get_span_context()
    if context.is_valid:
        event_dict.setdefault("trace_id", otel_trace.format_trace_id(context.trace_id))
    return event_dict


def _without_personal_data(logger: Any, method_name: str, event_dict: EventDict) -> EventDict:
    """A phone, a card or an address in the making of a log line never gets written."""
    cleaned: EventDict = {}
    for key, value in event_dict.items():
        if key == "color_message":
            # Uvicorn's copy of its own message with colour codes for a terminal.
            continue
        cleaned[key] = value if is_identifier(key) else safe(value)
    return cleaned


def _exception_text(logger: Any, method_name: str, event_dict: EventDict) -> EventDict:
    """The traceback goes into the line as text, masked like everything else."""
    info = event_dict.pop("exc_info", None)
    if not info:
        return event_dict
    kind, error, tb = sys.exc_info() if info is True else info
    if kind is not None:
        event_dict["exception"] = redact("".join(traceback.format_exception(kind, error, tb))).text[
            :LONG_TEXT_LIMIT
        ]
    return event_dict
