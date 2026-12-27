"""Спаны с семантикой OpenInference: трейс на ход, спан на узел, вызов модели, вызов инструмента.

Включается, только когда настройки того требуют: экспортёр в никуда тратит время и
добавляет шума. Каждое значение, попадающее в спан, сперва проходит через редуктор.
"""

from __future__ import annotations

import asyncio
import time
import traceback
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from openinference.semconv import trace as semconv
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanProcessor
from opentelemetry.trace import Span, Status, StatusCode

from app.config import Settings
from app.observability.redaction import LONG_TEXT_LIMIT, TEXT_LIMIT, attribute, safe

INSTRUMENTATION = "support-bot"
PACKAGE = "multi-agent-support"

#: Сколько символов трейсбека или того, что спросили у модели и что она ответила, несёт спан.
STACK_LIMIT = LONG_TEXT_LIMIT
LLM_TEXT_LIMIT = LONG_TEXT_LIMIT
PAUSED = "paused"

KIND = semconv.SpanAttributes.OPENINFERENCE_SPAN_KIND
Kinds = semconv.OpenInferenceSpanKindValues
INPUT = semconv.SpanAttributes.INPUT_VALUE
OUTPUT = semconv.SpanAttributes.OUTPUT_VALUE
MIME_TYPE = semconv.SpanAttributes.INPUT_MIME_TYPE
OUTPUT_MIME_TYPE = semconv.SpanAttributes.OUTPUT_MIME_TYPE
TEXT = "text/plain"


class Tracing:
    def __init__(
        self, settings: Settings | None, *, processor: SpanProcessor | None = None
    ) -> None:
        """Без настроек некуда экспортировать, и у процесса ничего не спрашивают.

        `processor` подставляется вместо экспортёра из настроек — как экспортёр в памяти в тесте.
        """
        self._settings = settings
        self._processor = processor
        self._provider: TracerProvider | None = None
        self._tracer: trace.Tracer = trace.NoOpTracer()

    @property
    def enabled(self) -> bool:
        return self._provider is not None

    def start(self) -> None:
        settings = self._settings
        if self._processor is None:
            if settings is None or not settings.tracing_enabled:
                return
            self._processor = BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otlp_endpoint))
        provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": settings.service_name if settings else "support-bot",
                    "service.version": _package_version(),
                    "deployment.environment": settings.environment if settings else "test",
                }
            )
        )
        provider.add_span_processor(self._processor)
        self._provider = provider
        self._tracer = provider.get_tracer(INSTRUMENTATION)

    async def stop(self) -> None:
        """Отправить накопленное в очереди до того, как процесс завершится."""
        provider, self._provider, self._tracer = self._provider, None, trace.NoOpTracer()
        if provider is not None:
            await asyncio.to_thread(provider.shutdown)

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: str = Kinds.CHAIN.value,
        attributes: Mapping[str, Any] | None = None,
        pause: type[BaseException] | None = None,
    ) -> Iterator[Span | None]:
        """Текущий спан, пока выполняется блок; `None`, когда экспорт трейсов выключен.

        `pause` — исключение, которым узел спрашивает клиента или
        оператора и останавливается: для спана это пауза, а не сбой.
        """
        if self._provider is None:
            yield None
            return
        with self._tracer.start_as_current_span(
            name,
            attributes=_attributes(kind, attributes or {}),
            # Исключение записываем здесь сами: стандартная запись оставила бы его в исходном виде.
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                yield span
            except BaseException as error:
                if pause is not None and isinstance(error, pause):
                    span.set_attribute(PAUSED, True)
                else:
                    # Тип исключения и кадры стека со всеми
                    # значениями, очищенными от персональных данных.
                    span.set_status(Status(StatusCode.ERROR, type(error).__name__))
                    assert error.__traceback__ is not None
                    span.add_event(
                        "exception",
                        {
                            "exception.type": type(error).__qualname__,
                            "exception.stacktrace": safe(
                                "".join(traceback.format_exception(error)), STACK_LIMIT
                            ),
                        },
                    )
                raise

    def finished(
        self,
        name: str,
        *,
        kind: str,
        attributes: Mapping[str, Any],
        duration_ms: int,
        error: str | None = None,
        text: str = "",
        output: str = "",
    ) -> None:
        """Спан для вызова, который уже закончился: время замерил вызывающий, как для вызова модели.

        Что вызов увидел и что сказал, записывается до
        конца спана: после этого записать уже ничего нельзя.
        """
        if self._provider is None:
            return
        ended = time.time_ns()
        span = self._tracer.start_span(
            name,
            start_time=ended - duration_ms * 1_000_000,
            attributes=_attributes(kind, attributes),
        )
        show(span, text=text, limit=LLM_TEXT_LIMIT)
        show(span, text=output, output=True, limit=LLM_TEXT_LIMIT)
        if error is not None:
            span.set_status(Status(StatusCode.ERROR, str(safe(error))[:200]))
        span.end(ended)


def show(span: Span | None, *, text: str, output: bool = False, limit: int = TEXT_LIMIT) -> None:
    """Положить очищенный текст на спан как его вход или выход."""
    if span is None or not text:
        return
    key = OUTPUT if output else INPUT
    span.set_attribute(key, attribute(key, text, limit))
    span.set_attribute(OUTPUT_MIME_TYPE if output else MIME_TYPE, TEXT)


def mark(span: Span | None, attributes: Mapping[str, Any]) -> None:
    """Записать на спан то, что решил шаг. Отсутствующие значения пропускаются."""
    if span is None:
        return
    for name, value in attributes.items():
        if value is not None:
            span.set_attribute(name, attribute(name, value))


def _attributes(kind: str, attributes: Mapping[str, Any]) -> dict[str, Any]:
    return {KIND: kind, **{name: attribute(name, value) for name, value in attributes.items()}}


def _package_version() -> str:
    try:
        return version(PACKAGE)
    except PackageNotFoundError:  # pragma: no cover - a checkout that was never installed
        return "unknown"
