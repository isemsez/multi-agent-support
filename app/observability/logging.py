"""structlog поверх стандартной библиотеки: одна строка на
событие, персональные данные маскируются, текста сообщений нет.

Всё, что пишет процесс, — включая uvicorn и библиотеки — проходит
через один форматтер, чтобы сборщик логов получал строки одного вида.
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
    """Пишет в тот stdout, который есть сейчас, а не в тот, что был при создании обработчика.

    Супервизор или тестовый фреймворк может заменить поток, пока процесс работает.
    Обработчик, привязанный к старому, пишет в закрытый файл, и об этом ничего не сообщает.
    """

    @property
    def stream(self) -> TextIO:
        return sys.stdout

    @stream.setter
    def stream(self, _: TextIO) -> None:
        pass


def configure_logging(level: str, *, console: bool = False) -> None:
    """По умолчанию JSON в stdout; `console` даёт те
    же поля в виде, который можно пробежать глазами."""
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
    # Цвет только для терминала. В конвейер или файл — будь то вывод, который захватывают
    # тесты, или лог, который читают позже, — строка пишется без цветовых кодов.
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
    """Трейс, к которому относится строка, когда код работает внутри трейса: берётся из спана."""
    context = otel_trace.get_current_span().get_span_context()
    if context.is_valid:
        event_dict.setdefault("trace_id", otel_trace.format_trace_id(context.trace_id))
    return event_dict


def _without_personal_data(logger: Any, method_name: str, event_dict: EventDict) -> EventDict:
    """Телефон, номер карты или адрес никогда не попадают в строку лога."""
    cleaned: EventDict = {}
    for key, value in event_dict.items():
        if key == "color_message":
            # Копия сообщения самого uvicorn, с цветовыми кодами для терминала.
            continue
        cleaned[key] = value if is_identifier(key) else safe(value)
    return cleaned


def _exception_text(logger: Any, method_name: str, event_dict: EventDict) -> EventDict:
    """Трейсбек попадает в строку как текст и маскируется, как всё остальное."""
    info = event_dict.pop("exc_info", None)
    if not info:
        return event_dict
    kind, error, tb = sys.exc_info() if info is True else info
    if kind is not None:
        event_dict["exception"] = redact("".join(traceback.format_exception(kind, error, tb))).text[
            :LONG_TEXT_LIMIT
        ]
    return event_dict
