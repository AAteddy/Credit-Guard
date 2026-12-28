from fastapi.testclient import TestClient

from credit_risk.api.main import app

from credit_risk.api.dependencies import get_predictor

from credit_risk.api.schemas import (
    CUSTOMER_REQUEST_EXAMPLE,
)

from credit_risk.api.metrics import (
    PREDICTION_REQUESTS_TOTAL,
)


class FailingPredictor:
    model_name = "credit-risk-xgboost"

    model_version = "1.0.0"

    def predict(self, raw_data):
        raise RuntimeError("Simulated model failure")


def test_failed_prediction_increments_failure_counter():
    counter = PREDICTION_REQUESTS_TOTAL.labels(
        model_name="credit-risk-xgboost",
        model_version="1.0.0",
        outcome="failure",
    )

    before = counter._value.get()

    app.dependency_overrides[get_predictor] = (
        lambda: FailingPredictor()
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

        assert counter._value.get() == before + 1

        assert (
            response.json()["error"]["code"]
            == "INTERNAL_SERVER_ERROR"
        )

        assert "Simulated model failure" not in response.text

    finally:
        app.dependency_overrides.pop(
            get_predictor,
            None,
        )