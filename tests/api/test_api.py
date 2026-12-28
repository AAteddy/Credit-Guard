import pytest

from fastapi.testclient import TestClient

from credit_risk.api.main import app


# @pytest.fixture(scope="module")
# def client():
#     with TestClient(app) as test_client:
#         yield test_client


# @pytest.fixture
# def customer_payload():
#     return {
#         "limit_bal": 200000,
#         "sex": 1,
#         "education": 2,
#         "marriage": 1,
#         "age": 35,

#         "pay_0": 0,
#         "pay_2": 0,
#         "pay_3": 0,
#         "pay_4": 0,
#         "pay_5": 0,
#         "pay_6": 0,

#         "bill_amt1": 45000,
#         "bill_amt2": 42000,
#         "bill_amt3": 40000,
#         "bill_amt4": 38000,
#         "bill_amt5": 35000,
#         "bill_amt6": 32000,

#         "pay_amt1": 10000,
#         "pay_amt2": 9500,
#         "pay_amt3": 9000,
#         "pay_amt4": 8500,
#         "pay_amt5": 8000,
#         "pay_amt6": 7500,
#     }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_model_info_endpoint(client):
    response = client.get("/model/info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_name"] == "credit-risk-xgboost"
    assert data["model_version"] == "1.0.0"
    assert data["decision_threshold"] == 0.3


def test_single_prediction(client, customer_payload):
    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["default_probability"] <= 1
    assert data["predicted_class"] in (0, 1)

    assert data["model_name"] == "credit-risk-xgboost"
    assert data["model_version"] == "1.0.0"


def test_batch_prediction(client, customer_payload):
    response = client.post(
        "/predict/batch",
        json={
            "customers": [
                customer_payload,
                customer_payload,
            ]
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 2
    assert len(data["predictions"]) == 2

    for prediction in data["predictions"]:
        assert 0 <= prediction["default_probability"] <= 1
        assert prediction["predicted_class"] in (0, 1)


def test_missing_required_feature(client, customer_payload):
    customer_payload.pop("limit_bal")

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 422


def test_invalid_credit_limit(client, customer_payload):
    customer_payload["limit_bal"] = -1000

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 422


def test_unexpected_feature(client, customer_payload):
    customer_payload["unexpected_feature"] = 100

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 422


def test_empty_batch_is_rejected(client):
    response = client.post(
        "/predict/batch",
        json={"customers": []},
    )

    assert response.status_code == 422


def test_invalid_category_is_rejected(
    client,
    customer_payload,
):
    customer_payload["sex"] = 99

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 422


def test_decision_policy_consistency(
    client,
    customer_payload,
):
    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 200

    data = response.json()

    probability = data["default_probability"]
    predicted_class = data["predicted_class"]

    expected_class = int(probability >= 0.3)

    assert predicted_class == expected_class


def test_single_and_batch_predictions_match(
    client,
    customer_payload,
):
    single_response = client.post(
        "/predict",
        json=customer_payload,
    )

    batch_response = client.post(
        "/predict/batch",
        json={"customers": [customer_payload]},
    )

    assert single_response.status_code == 200
    assert batch_response.status_code == 200

    single = single_response.json()
    batch = batch_response.json()["predictions"][0]

    assert single["default_probability"] == pytest.approx(
        batch["default_probability"]
    )

    assert single["predicted_class"] == batch["predicted_class"]