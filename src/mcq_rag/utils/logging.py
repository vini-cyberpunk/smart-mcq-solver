"""Structured logging utilities supporting rich console and JSON log formatting."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from typing import Any


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON for production observability."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str | None = None, json_logs: bool = False) -> logging.Logger:
    """Configure root package logger idempotently."""
    resolved = (level or os.environ.get("MCQ_RAG_LOG_LEVEL") or "INFO").upper()
    logger = logging.getLogger("mcq_rag")
    logger.setLevel(getattr(logging, resolved, logging.INFO))
    logger.handlers.clear()
    handler = logging.StreamHandler()
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        )
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the mcq_rag namespace."""
    root = logging.getLogger("mcq_rag")
    if not root.handlers:
        configure_logging()
    return logging.getLogger(name)
