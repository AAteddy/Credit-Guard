from unittest.mock import patch

from fastapi.testclient import TestClient

from credit_risk.api.main import app
from credit_risk.api.dependencies import get_predictor

from credit_risk.api.schemas import (
    CUSTOMER_REQUEST_EXAMPLE,
)

from credit_risk.validation import InputValidationError


class MockPredictor:
    model_name = "credit-risk-xgboost"
    model_version = "1.0.0"

    def predict(self, raw_data):
        raise RuntimeError("Internal model failure")


class InvalidInputPredictor:
    model_name = "credit-risk-xgboost"
    model_version = "1.0.0"

    def predict(self, raw_data):
        raise InputValidationError(
            "Invalid input data"
        )


def test_unexpected_exception_returns_500():
    app.dependency_overrides[get_predictor] = (
        lambda: MockPredictor()
    )

    try:
        with TestClient(
            app,
            raise_server_exceptions=False,
        ) as client:

            response = client.post(
                "/predict",
                json=CUSTOMER_REQUEST_EXAMPLE,
            )

        assert response.status_code == 500

        body = response.json()

        assert (
            body["error"]["code"]
            == "INTERNAL_SERVER_ERROR"
        )

        assert (
            body["error"]["message"]
            == "An unexpected internal server error occurred."
        )

        assert body["error"]["details"] == []

        assert "X-Request-ID" in response.headers

        assert "Internal model failure" not in response.text

    finally:
        app.dependency_overrides.pop(
            get_predictor,
            None,
        )


def test_domain_validation_error_returns_422():
    app.dependency_overrides[get_predictor] = (
        lambda: InvalidInputPredictor()
    )

    try:
        with TestClient(app) as client:

            response = client.post(
                "/predict",
                json=CUSTOMER_REQUEST_EXAMPLE,
            )

        assert response.status_code == 422

        body = response.json()

        assert (
            body["error"]["code"]
            == "VALIDATION_ERROR"
        )

        assert (
            body["error"]["message"]
            == "Invalid customer data."
        )

        assert "X-Request-ID" in response.headers

    finally:
        app.dependency_overrides.pop(
            get_predictor,
            None,
        )


def test_unknown_route_returns_structured_error():
    with TestClient(app) as client:
        response = client.get("/unknown-route")

    assert response.status_code == 404

    assert response.json() == {
        "error": {
            "code": "HTTP_404",
            "message": "Not Found",
            "details": [],
        }
    }