import pytest
import json
from credit_risk.api.schemas import (
    MAX_BATCH_SIZE,
    BatchPredictionRequest
)


# ============================================================
# Categorical Domain Validation
# ============================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("sex", 0),
        ("sex", 3),
        ("sex", 99),
        ("education", -1),
        ("education", 7),
        ("marriage", -1),
        ("marriage", 4),
    ],
)
def test_invalid_category_is_rejected(
    client,
    customer_payload,
    field,
    value,
):

    customer_payload[field] = value

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 422

    data = response.json()

    assert data["error"]["code"] == "VALIDATION_ERROR"

    assert any(
        detail["location"] == ["body", field]
        for detail in data["error"]["details"]
    )


# ============================================================
# Repayment Status Validation
# ============================================================

@pytest.mark.parametrize(
    "field",
    [
        "pay_0",
        "pay_2",
        "pay_3",
        "pay_4",
        "pay_5",
        "pay_6",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-3, 9, 100],
)
def test_invalid_repayment_status_is_rejected(
    client,
    customer_payload,
    field,
    value,
):

    customer_payload[field] = value

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 422


@pytest.mark.parametrize("value", [-2, 8])
def test_repayment_status_boundaries(
    client,
    customer_payload,
    value,
):

    customer_payload["pay_0"] = value

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 200


# ============================================================
# Strict Type Validation
# ============================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("age", "35"),
        ("age", True),
        ("age", 35.5),
        ("sex", "1"),
        ("limit_bal", "200000"),
        ("bill_amt1", "invalid"),
        ("pay_amt1", None),
        ("pay_0", False),
    ],
)
def test_invalid_data_types_are_rejected(
    client,
    customer_payload,
    field,
    value,
):

    customer_payload[field] = value

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 422


# ============================================================
# Monetary Domain Validation
# ============================================================

@pytest.mark.parametrize(
    "field",
    [
        "pay_amt1",
        "pay_amt2",
        "pay_amt3",
        "pay_amt4",
        "pay_amt5",
        "pay_amt6",
    ],
)
def test_negative_payment_is_rejected(
    client,
    customer_payload,
    field,
):

    customer_payload[field] = -100

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 422


def test_negative_billing_amount_is_accepted(
    client,
    customer_payload,
):

    customer_payload["bill_amt1"] = -5000

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 200


def test_zero_payment_is_accepted(
    client,
    customer_payload,
):

    customer_payload["pay_amt1"] = 0

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 200


# ============================================================
# Age and Credit Limit Validation
# ============================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("age", 0),
        ("age", -1),
        ("limit_bal", 0),
        ("limit_bal", -100),
    ],
)
def test_non_positive_values_are_rejected(
    client,
    customer_payload,
    field,
    value,
):

    customer_payload[field] = value

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 422


# ============================================================
# Batch Request Validation
# ============================================================

def test_batch_exceeding_maximum_size_is_rejected(
    client,
    customer_payload,
):

    response = client.post(
        "/predict/batch",
        json={
            "customers": [
                customer_payload
            ] * (MAX_BATCH_SIZE + 1)
        },
    )

    assert response.status_code == 422


def test_batch_with_invalid_customer_is_rejected(
    client,
    customer_payload,
):

    invalid_customer = {
        **customer_payload,
        "sex": 99,
    }

    response = client.post(
        "/predict/batch",
        json={
            "customers": [
                customer_payload,
                invalid_customer,
            ]
        },
    )

    assert response.status_code == 422

    details = response.json()["error"]["details"]

    assert any(
        detail["location"] == [
            "body",
            "customers",
            1,
            "sex",
        ]
        for detail in details
    )


def test_unexpected_batch_fields_are_rejected(
    client,
    customer_payload,
):

    response = client.post(
        "/predict/batch",
        json={
            "customers": [customer_payload],
            "unexpected": True,
        },
    )

    assert response.status_code == 422


# ============================================================
# Error Response Contract
# ============================================================

def test_validation_error_response_contract(
    client,
    customer_payload,
):

    customer_payload["age"] = -1

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 422

    data = response.json()

    assert "error" in data

    error = data["error"]

    assert error["code"] == "VALIDATION_ERROR"

    assert error["message"] == (
        "Request validation failed."
    )

    assert isinstance(error["details"], list)

    assert len(error["details"]) > 0

    for detail in error["details"]:

        assert "location" in detail
        assert "type" in detail
        assert "message" in detail

        assert "input" not in detail
        assert "ctx" not in detail


# ============================================================
# Successful Response Contract
# ============================================================

def test_prediction_response_contract(
    client,
    customer_payload,
):

    response = client.post(
        "/predict",
        json=customer_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert set(data) == {
        "default_probability",
        "predicted_class",
        "model_name",
        "model_version",
    }

    assert 0 <= data["default_probability"] <= 1

    assert data["predicted_class"] in (0, 1)

    assert isinstance(data["model_name"], str)

    assert isinstance(data["model_version"], str)


def test_batch_response_contract(
    client,
    customer_payload,
):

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

    assert set(data) == {
        "predictions",
        "count",
    }

    assert data["count"] == 2

    assert len(data["predictions"]) == 2

    for prediction in data["predictions"]:

        assert 0 <= prediction["default_probability"] <= 1

        assert prediction["predicted_class"] in (0, 1)
        



@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_values_are_rejected(
    client,
    customer_payload,
    value,
):

    customer_payload["bill_amt1"] = value

    response = client.post(
        "/predict",
        content=json.dumps(
            customer_payload,
            allow_nan=True,
        ),
        headers={
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 422
    



def test_maximum_batch_size_is_accepted(
    customer_payload,
):

    request = BatchPredictionRequest(
        customers=[
            customer_payload
        ] * MAX_BATCH_SIZE
    )

    assert len(request.customers) == MAX_BATCH_SIZE