import numpy as np
import pandas as pd
import pytest

from credit_risk.model import CreditRiskPredictor
from credit_risk.validation import InputValidationError


pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def predictor():
    """Load the actual saved model and decision policy once."""
    return CreditRiskPredictor()


def test_single_customer_prediction(
    predictor,
    valid_customer_data,
):
    results = predictor.predict(valid_customer_data)

    assert list(results.columns) == [
        "default_probability",
        "predicted_class",
    ]
    assert len(results) == 1
    assert results.index.equals(valid_customer_data.index)
    assert results["default_probability"].between(0, 1).all()
    assert results["predicted_class"].isin([0, 1]).all()


def test_batch_prediction(
    predictor,
    valid_customer_batch,
):
    results = predictor.predict(valid_customer_batch)

    assert len(results) == len(valid_customer_batch)
    assert results.index.equals(valid_customer_batch.index)
    assert results["default_probability"].between(0, 1).all()
    assert results["predicted_class"].isin([0, 1]).all()


def test_decision_policy_consistency(
    predictor,
    valid_customer_batch,
):
    results = predictor.predict(valid_customer_batch)

    expected_classes = (
        results["default_probability"] >= 0.30
    ).astype(int)

    np.testing.assert_array_equal(
        results["predicted_class"].to_numpy(),
        expected_classes.to_numpy(),
    )


def test_repeated_predictions_are_consistent(
    predictor,
    valid_customer_batch,
):
    first = predictor.predict(valid_customer_batch)
    second = predictor.predict(valid_customer_batch)

    pd.testing.assert_frame_equal(
        first,
        second,
        check_exact=False,
        rtol=1e-6,
        atol=1e-8,
    )


def test_missing_feature_is_rejected(
    predictor,
    valid_customer_data,
):
    invalid_data = valid_customer_data.drop(columns=["age"])

    with pytest.raises(InputValidationError):
        predictor.predict(invalid_data)


def test_non_finite_value_is_rejected(
    predictor,
    valid_customer_data,
):
    invalid_data = valid_customer_data.copy()
    
    # Convert the integer column to float
    invalid_data["limit_bal"] = (
        invalid_data["limit_bal"].astype(float)
    )

    # Introduce an invalid non-finite value
    invalid_data.loc[0, "limit_bal"] = np.inf

    with pytest.raises(InputValidationError):
        predictor.predict(invalid_data)