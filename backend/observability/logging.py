"""Structured JSON logging configuration for IntelliDesk."""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from backend.config import LOG_LEVEL

_STANDARD_RECORD_ATTRS = frozenset(logging.makeLogRecord({}).__dict__.keys()) | {
    "message",
    "asctime",
}


class StructuredJsonFormatter(logging.Formatter):
    """Render log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str | None = None) -> None:
    """Configure root/application logging with structured JSON output."""
    resolved_level = getattr(logging, (level or LOG_LEVEL).upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(StructuredJsonFormatter())

    app_logger = logging.getLogger("intellidesk")
    app_logger.setLevel(resolved_level)
    app_logger.handlers.clear()
    app_logger.addHandler(handler)
    app_logger.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the intellidesk structured logging namespace."""
    if not logging.getLogger("intellidesk").handlers:
        configure_logging()
    short = name if name.startswith("intellidesk.") else f"intellidesk.{name}"
    return logging.getLogger(short)
