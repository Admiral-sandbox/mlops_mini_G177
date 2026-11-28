"""Structured JSON logging configuration for MP158 FastAPI service.
Outputs single-line JSON log events directly to stdout (never to disk).
"""
import json
import logging
import sys
from typing import Any, Dict


class JSONFormatter(logging.Formatter):
    """Custom logging formatter outputting single-line JSON messages."""

    def format(self, record: logging.LogRecord) -> str:
        if isinstance(record.msg, dict):
            # Copy the event so formatting cannot mutate the caller's payload.
            log_data = dict(record.msg)
        else:
            log_data = {
                "message": record.getMessage(),
                "level": record.levelname,
                "name": record.name,
            }
        # ``json.dumps`` escapes embedded newlines, preserving one event per
        # stdout line. Compact separators keep the stream efficient for
        # Kubernetes log collectors.
        return json.dumps(log_data, default=str, ensure_ascii=False, separators=(",", ":"))


def setup_json_logging() -> logging.Logger:
    """Configure stdout root handler with JSON formatter."""
    logger = logging.getLogger("mp158_prediction_service")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Clear existing handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)

    return logger
