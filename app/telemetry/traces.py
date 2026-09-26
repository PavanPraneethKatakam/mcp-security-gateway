from __future__ import annotations

import logging
from typing import Any

_logger = logging.getLogger(__name__)

_provider: Any = None
_in_memory_exporter: Any = None


def _import_in_memory_span_exporter() -> Any:
    try:
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        return InMemorySpanExporter
    except ImportError:
        from opentelemetry.sdk.trace.export import InMemorySpanExporter

        return InMemorySpanExporter


def setup_tracing(
    service_name: str = "mcp-security-gateway",
    otlp_endpoint: str | None = None,
    console: bool = False,
) -> None:
    """Configure the module-level TracerProvider once."""
    global _provider, _in_memory_exporter

    if _provider is not None:
        return

    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
        SimpleSpanProcessor,
    )

    provider = TracerProvider(
        resource=Resource(attributes={"service.name": service_name})
    )

    in_memory_exporter_cls = _import_in_memory_span_exporter()
    in_memory_exporter = in_memory_exporter_cls()
    provider.add_span_processor(SimpleSpanProcessor(in_memory_exporter))

    if console:
        provider.add_span_processor(
            SimpleSpanProcessor(ConsoleSpanExporter())
        )

    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint))
            )
        except Exception as exc:  # pragma: no cover - OTLP is optional
            _logger.warning(
                "Failed to configure OTLP exporter; continuing without it: %s", exc
            )

    _provider = provider
    _in_memory_exporter = in_memory_exporter


def get_tracer(name: str = "gateway") -> Any:
    """Return a tracer from the module-level provider."""
    global _provider

    if _provider is None:
        setup_tracing()

    assert _provider is not None
    return _provider.get_tracer(name)


def get_finished_spans() -> list[Any]:
    """Return spans retained by the in-memory exporter."""
    global _in_memory_exporter

    if _in_memory_exporter is None:
        setup_tracing()

    assert _in_memory_exporter is not None
    return list(_in_memory_exporter.get_finished_spans())


def clear_spans() -> None:
    """Clear spans retained by the in-memory exporter."""
    global _in_memory_exporter

    if _in_memory_exporter is None:
        setup_tracing()

    assert _in_memory_exporter is not None
    _in_memory_exporter.clear()


def current_trace_id() -> str | None:
    """Return the current OpenTelemetry trace ID as a 32-character hex string."""
    try:
        from opentelemetry.trace import get_current_span

        span = get_current_span()
        if span is None:
            return None

        ctx = span.get_span_context()
        if ctx.is_valid:
            return format(ctx.trace_id, "032x")
    except Exception:
        return None

    return None


def span_attributes_for_scores(scores: dict[str, float]) -> dict[str, float]:
    """Convert dimension scores to span attributes."""
    return {f"risk.{dimension}": float(value) for dimension, value in scores.items()}

