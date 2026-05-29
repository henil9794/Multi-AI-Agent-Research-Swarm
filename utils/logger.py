"""Structured JSON logging for the Research Swarm.

Every log record is emitted as a single JSON line, which makes the output easy
to ship to log aggregators (Loki, CloudWatch, Datadog, ...) while still being
readable in a terminal. Use :func:`get_logger` to obtain a configured logger.
"""

import json
import logging
import sys
from datetime import datetime, timezone

_CONFIGURED_LOGGERS: set[str] = set()


class JsonFormatter(logging.Formatter):
    """Format log records as compact single-line JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        # Attach any extra fields passed via ``logger.info(..., extra={...})``.
        for key, value in record.__dict__.items():
            if key not in _RESERVED_ATTRS and not key.startswith("_"):
                payload[key] = value
        return json.dumps(payload, default=str)


# Standard LogRecord attributes we should not duplicate into the JSON payload.
_RESERVED_ATTRS = {
    "args", "asctime", "created", "exc_info", "exc_text", "filename",
    "funcName", "levelname", "levelno", "lineno", "module", "msecs",
    "message", "msg", "name", "pathname", "process", "processName",
    "relativeCreated", "stack_info", "thread", "threadName", "taskName",
}


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger configured to emit structured JSON to stderr."""
    logger = logging.getLogger(name)
    if name not in _CONFIGURED_LOGGERS:
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
        _CONFIGURED_LOGGERS.add(name)
    return logger
