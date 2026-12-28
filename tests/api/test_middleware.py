from uuid import UUID

from fastapi.testclient import TestClient

from credit_risk.api.main import app


def test_health_response_contains_request_id():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200

    assert "X-Request-ID" in response.headers

    request_id = response.headers["X-Request-ID"]

    assert UUID(request_id).version == 4


def test_each_request_has_unique_request_id():
    with TestClient(app) as client:
        first_response = client.get("/health")
        second_response = client.get("/health")

    assert (
        first_response.headers["X-Request-ID"]
        != second_response.headers["X-Request-ID"]
    )


def test_validation_error_contains_request_id():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={},
        )

    assert response.status_code == 422

    assert "X-Request-ID" in response.headers

    assert UUID(
        response.headers["X-Request-ID"]
    ).version == 4


def test_not_found_contains_request_id():
    with TestClient(app) as client:
        response = client.get("/nonexistent")

    assert response.status_code == 404

    assert "X-Request-ID" in response.headers