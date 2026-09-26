from __future__ import annotations

import json
import logging
import sys
import traceback
from datetime import datetime, timezone
from typing import Any

_REDACTOR: Any = None

_STANDARD_ATTRS = frozenset(
    {
        "name",
        "msg",
        "args",
        "created",
        "filename",
        "module",
        "funcName",
        "lineno",
        "levelname",
        "levelno",
        "pathname",
        "msecs",
        "message",
        "stack_info",
        "exc_info",
        "exc_text",
        "thread",
        "threadName",
        "process",
        "processName",
        "relativeCreated",
        "taskName",
    }
)


def _redact(value: Any) -> Any:
    global _REDACTOR

    if _REDACTOR is None:
        try:
            from app.security.pii_detector import get_detector

            detector = get_detector()
            _REDACTOR = detector if detector is not None else False
        except Exception:
            _REDACTOR = False

    if _REDACTOR is False:
        return value

    try:
        return _REDACTOR.redact_value(value)
    except Exception:
        return value


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {_sanitize(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, str):
        return _redact(value)
    return value


def _current_trace_identifiers() -> tuple[str | None, str | None]:
    try:
        from opentelemetry.trace import get_current_span

        span = get_current_span()
        if span is None:
            return None, None

        ctx = span.get_span_context()
        if ctx.is_valid:
            return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")
    except Exception:
        pass

    return None, None


class JsonFormatter(logging.Formatter):
    """Emit one JSON object per log record, redacting PII/secrets."""

    def format(self, record: logging.LogRecord) -> str:
        extras: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key in _STANDARD_ATTRS or key.startswith("_"):
                continue
            extras[key] = _sanitize(value)

        payload: dict[str, Any] = extras
        payload["ts"] = (
            datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        payload["level"] = record.levelname
        payload["logger"] = record.name
        payload["message"] = _sanitize(record.getMessage())

        trace_id, span_id = _current_trace_identifiers()
        if trace_id is not None and span_id is not None:
            payload["trace_id"] = trace_id
            payload["span_id"] = span_id

        if record.exc_info and isinstance(record.exc_info, tuple) and record.exc_info[0]:
            payload["exc_info"] = _sanitize(
                "".join(traceback.format_exception(*record.exc_info))
            )

        return json.dumps(payload, default=str, ensure_ascii=False)


def _level_from_string(level: str) -> int:
    return getattr(logging, level.upper(), logging.INFO)


def configure_logging(level: str = "INFO", json_output: bool = True) -> None:
    """Configure root logging once, writing to stderr."""
    root = logging.getLogger()

    for handler in list(root.handlers):
        if getattr(handler, "_gateway_telemetry_handler", False):
            root.removeHandler(handler)
            handler.close()

    root.handlers = []

    handler = logging.StreamHandler(sys.stderr)
    if json_output:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
    handler._gateway_telemetry_handler = True

    root.addHandler(handler)
    root.setLevel(_level_from_string(level))

    for noisy in ("httpx", "urllib3", "transformers", "mcp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(name)


audit_logger = logging.getLogger("gateway.audit")

