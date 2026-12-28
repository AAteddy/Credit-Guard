from fastapi.testclient import TestClient

from credit_risk.api.main import app

from credit_risk.api.schemas import (
    CUSTOMER_REQUEST_EXAMPLE,
)

from credit_risk.api.metrics import (
    PREDICTION_REQUESTS_TOTAL,
    CUSTOMERS_PREDICTED_TOTAL,
    PREDICTION_BATCH_SIZE,
)


MODEL_LABELS = {
    "model_name": "credit-risk-xgboost",
    "model_version": "1.0.0",
}


def test_single_prediction_increments_metrics():
    prediction_counter = PREDICTION_REQUESTS_TOTAL.labels(
        **MODEL_LABELS,
        outcome="success",
    )

    customer_counter = CUSTOMERS_PREDICTED_TOTAL.labels(
        **MODEL_LABELS,
    )

    before_requests = prediction_counter._value.get()

    before_customers = customer_counter._value.get()

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=CUSTOMER_REQUEST_EXAMPLE,
        )

    assert response.status_code == 200

    assert (
        prediction_counter._value.get()
        == before_requests + 1
    )

    assert (
        customer_counter._value.get()
        == before_customers + 1
    )


def test_batch_prediction_increments_customer_count():
    customer_counter = CUSTOMERS_PREDICTED_TOTAL.labels(
        **MODEL_LABELS,
    )

    before = customer_counter._value.get()

    customers = [
        CUSTOMER_REQUEST_EXAMPLE.copy()
        for _ in range(3)
    ]

    with TestClient(app) as client:
        response = client.post(
            "/predict/batch",
            json={
                "customers": customers,
            },
        )

    assert response.status_code == 200

    assert response.json()["count"] == 3

    assert customer_counter._value.get() == before + 3


def test_batch_size_is_recorded():
    histogram = PREDICTION_BATCH_SIZE.labels(
        **MODEL_LABELS,
    )

    before = histogram._sum.get()

    customers = [
        CUSTOMER_REQUEST_EXAMPLE.copy()
        for _ in range(5)
    ]

    with TestClient(app) as client:
        response = client.post(
            "/predict/batch",
            json={
                "customers": customers,
            },
        )

    assert response.status_code == 200

    assert histogram._sum.get() == before + 5