import json
import logging

from credit_risk.logging_config import JsonFormatter


def test_json_formatter_outputs_valid_json():
    formatter = JsonFormatter()

    record = logging.LogRecord(
        name="credit_risk.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="prediction_completed",
        args=(),
        exc_info=None,
    )

    record.batch_size = 5
    record.model_version = "1.0.0"
    record.duration_ms = 12.5

    result = formatter.format(record)

    data = json.loads(result)

    assert data["level"] == "INFO"

    assert data["logger"] == "credit_risk.test"

    assert data["event"] == "prediction_completed"

    assert data["batch_size"] == 5

    assert data["model_version"] == "1.0.0"

    assert data["duration_ms"] == 12.5

    assert "timestamp" in data


def test_json_formatter_excludes_unapproved_fields():
    formatter = JsonFormatter()

    record = logging.LogRecord(
        name="credit_risk.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="test_event",
        args=(),
        exc_info=None,
    )

    record.customer_data = {
        "example": "sensitive information"
    }

    data = json.loads(
        formatter.format(record)
    )

    assert "customer_data" not in data