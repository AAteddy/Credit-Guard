from fastapi.testclient import TestClient

from credit_risk.api.main import app

from credit_risk.api.metrics import (
    HTTP_REQUESTS_TOTAL,
    HTTP_REQUEST_DURATION_SECONDS,
    HTTP_ERRORS_TOTAL,
    MODEL_LOADED,
)


def test_metrics_endpoint_returns_prometheus_format():
    with TestClient(app) as client:
        response = client.get("/metrics")

    assert response.status_code == 200

    assert "text/plain" in response.headers["content-type"]

    assert "credit_guard_model_loaded" in response.text


def test_http_request_counter_increases():
    counter = HTTP_REQUESTS_TOTAL.labels(
        method="GET",
        endpoint="/health",
        status_code="200",
    )

    before = counter._value.get()

    with TestClient(app) as client:
        response = client.get("/health")

    after = counter._value.get()

    assert response.status_code == 200

    assert after == before + 1


def test_http_request_duration_is_recorded():
    labels = {
        "method": "GET",
        "endpoint": "/health",
    }

    before = HTTP_REQUEST_DURATION_SECONDS.labels(
        **labels
    )._sum.get()

    with TestClient(app) as client:
        response = client.get("/health")

    after = HTTP_REQUEST_DURATION_SECONDS.labels(
        **labels
    )._sum.get()

    assert response.status_code == 200

    assert after > before


def test_http_error_counter_increases():
    counter = HTTP_ERRORS_TOTAL.labels(
        method="GET",
        endpoint="unmatched",
        status_code="404",
    )

    before = counter._value.get()

    with TestClient(app) as client:
        response = client.get("/missing-endpoint")

    after = counter._value.get()

    assert response.status_code == 404

    assert after == before + 1


def test_model_availability_lifecycle():
    gauge = MODEL_LOADED.labels(
        model_name="credit-risk-xgboost",
        model_version="1.0.0",
    )

    with TestClient(app):
        assert gauge._value.get() == 1

    assert gauge._value.get() == 0