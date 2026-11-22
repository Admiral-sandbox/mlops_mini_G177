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
            log_data = record.msg
        else:
            log_data = {
                "message": record.getMessage(),
                "level": record.levelname,
                "name": record.name,
            }
        return json.dumps(log_data)


def setup_json_logging() -> logging.Logger:
    """Configure stdout root handler with JSON formatter."""
    logger = logging.getLogger("mp158_prediction_service")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Clear existing handlers
    if logger.hasHandlers():
        logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)

    return logger
