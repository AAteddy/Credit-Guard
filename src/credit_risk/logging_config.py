import json
import logging

from datetime import datetime, timezone
from logging.config import dictConfig


class JsonFormatter(logging.Formatter):
    """
    Format application logs as structured JSON.
    """

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=timezone.utc,
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }

        # Include explicitly supplied structured metadata.
        allowed_fields = (
            "request_id",
            "method",
            "path",
            "status_code",
            "duration_ms",
            "batch_size",
            "model_name",
            "model_version",
            "exception_type",
        )

        for field in allowed_fields:
            if hasattr(record, field):
                log_data[field] = getattr(record, field)

        return json.dumps(
            log_data,
            ensure_ascii=False,
            default=str,
        )


def configure_logging() -> None:
    """
    Configure structured application logging.
    """

    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "json": {
                    "()": JsonFormatter,
                },
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "json",
                    "stream": "ext://sys.stdout",
                },
            },
            "loggers": {
                "credit_risk": {
                    "handlers": ["console"],
                    "level": "INFO",
                    "propagate": False,
                },
            },
        }
    )