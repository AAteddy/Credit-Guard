import numpy as np
import pytest

from credit_risk.model import (
    CreditRiskPredictor,
    DecisionPolicyError,
)


@pytest.fixture
def predictor():
    """
    Create a predictor without loading model artifacts.
    """

    predictor = CreditRiskPredictor.__new__(
        CreditRiskPredictor
    )

    predictor.threshold = 0.30
    predictor.positive_class = 1
    predictor.negative_class = 0

    return predictor


# test Probabilities below the threshold
def test_probabilities_below_threshold(predictor):

    probabilities = np.array([
        0.00,
        0.10,
        0.20,
        0.2999,
    ])

    expected = np.array([
        0,
        0,
        0,
        0,
    ])

    predictions = predictor.apply_decision_policy(
        probabilities
    )

    np.testing.assert_array_equal(
        predictions,
        expected,
    )
    
    
# test Probabilities above the threshold
def test_probabilities_above_threshold(predictor):

    probabilities = np.array([
        0.3001,
        0.45,
        0.75,
        1.00,
    ])

    expected = np.array([
        1,
        1,
        1,
        1,
    ])

    predictions = predictor.apply_decision_policy(
        probabilities
    )

    np.testing.assert_array_equal(
        predictions,
        expected,
    )
    
# test Exact threshold boundary
def test_probability_at_threshold(predictor):

    probabilities = np.array([
        0.30,
    ])

    expected = np.array([
        1,
    ])

    predictions = predictor.apply_decision_policy(
        probabilities
    )

    np.testing.assert_array_equal(
        predictions,
        expected,
    )
    
# test Mixed batch predictions
def test_mixed_batch_predictions(predictor):

    probabilities = np.array([
        0.05,
        0.29,
        0.30,
        0.45,
        0.90,
    ])

    expected = np.array([
        0,
        0,
        1,
        1,
        1,
    ])

    predictions = predictor.apply_decision_policy(
        probabilities
    )

    np.testing.assert_array_equal(
        predictions,
        expected,
    )

    assert predictions.shape == probabilities.shape

# test Invalid probability dimensions
@pytest.mark.parametrize(
    "probabilities",
    [
        np.array(0.25),
        np.array([[0.25]]),
        np.array([[0.25, 0.75]]),
    ],
)
def test_invalid_probability_dimensions(
    predictor,
    probabilities,
):

    with pytest.raises(
        DecisionPolicyError,
        match="one-dimensional",
    ):
        predictor.apply_decision_policy(
            probabilities
        )
        
# test Empty probability array
def test_empty_probability_array(predictor):

    probabilities = np.array([])

    with pytest.raises(
        DecisionPolicyError,
        match="cannot be empty",
    ):
        predictor.apply_decision_policy(
            probabilities
        )
        
# test Non-finite probabilities
@pytest.mark.parametrize(
    "invalid_value",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_non_finite_probabilities(
    predictor,
    invalid_value,
):

    probabilities = np.array([
        0.20,
        invalid_value,
    ])

    with pytest.raises(
        DecisionPolicyError,
        match="finite",
    ):
        predictor.apply_decision_policy(
            probabilities
        )
        
# test Probabilities outside the valid range
@pytest.mark.parametrize(
    "invalid_value",
    [
        -0.01,
        1.01,
        -1.0,
        2.0,
    ],
)
def test_probability_outside_valid_range(
    predictor,
    invalid_value,
):

    probabilities = np.array([
        0.20,
        invalid_value,
    ])

    with pytest.raises(
        DecisionPolicyError,
        match="between 0 and 1",
    ):
        predictor.apply_decision_policy(
            probabilities
        )

# test Non-numeric probabilities
def test_non_numeric_probabilities(predictor):

    probabilities = [
        0.20,
        "invalid",
    ]

    with pytest.raises(
        DecisionPolicyError,
        match="numeric values",
    ):
        predictor.apply_decision_policy(
            probabilities
        )
        
# test Configurable decision threshold
def test_custom_decision_threshold(predictor):

    predictor.threshold = 0.50

    probabilities = np.array([
        0.29,
        0.49,
        0.50,
        0.75,
    ])

    expected = np.array([
        0,
        0,
        1,
        1,
    ])

    predictions = predictor.apply_decision_policy(
        probabilities
    )

    np.testing.assert_array_equal(
        predictions,
        expected,
    )
    
# test Single customer prediction
def test_single_customer_decision(predictor):

    probabilities = np.array([
        0.24851969,
    ])

    predictions = predictor.apply_decision_policy(
        probabilities
    )

    assert predictions.shape == (1,)
    assert predictions[0] == 0
    
