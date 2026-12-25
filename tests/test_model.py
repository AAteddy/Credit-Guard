import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from credit_risk.config import MANIFEST_PATH
from credit_risk.model import (
    CreditRiskPredictor,
    ModelPredictionError,
)
from credit_risk.validation import (
    RAW_INPUT_FEATURES,
    InputValidationError,
)


@pytest.fixture
def valid_raw_input():
    """Create a valid customer input."""

    data = {
        feature: 1
        for feature in RAW_INPUT_FEATURES
    }

    data.update({
        "limit_bal": 50000,
        "sex": 1,
        "education": 2,
        "marriage": 1,
        "age": 35,
        "pay_0": -2,
        "bill_amt1": -500,
    })

    return pd.DataFrame([data])


@pytest.fixture
def mock_predictor():
    """Create a predictor without loading the real model."""

    with open(MANIFEST_PATH, "r") as file:
        manifest = json.load(file)

    predictor = CreditRiskPredictor.__new__(
        CreditRiskPredictor
    )

    predictor.manifest = manifest
    predictor.positive_class = 1
    predictor.negative_class = 0
    predictor.threshold = 0.30

    predictor.model = MagicMock()
    predictor.model.classes_ = np.array([0, 1])

    predictor.model.predict_proba.return_value = np.array([
        [0.75, 0.25]
    ])

    return predictor


# Test successful predictions
# test successful probability prediction
def test_predict_probability_success(
    mock_predictor,
    valid_raw_input,
):
    result = mock_predictor.predict_probability(
        valid_raw_input
    )

    assert isinstance(result, np.ndarray)

    assert result.shape == (1,)

    np.testing.assert_allclose(
        result,
        [0.25],
    )

    mock_predictor.model.predict_proba.assert_called_once()
    
    
# test batch prediction
def test_predict_probability_batch(
    mock_predictor,
    valid_raw_input,
):
    batch_input = pd.concat(
        [valid_raw_input] * 3,
        ignore_index=True,
    )

    mock_predictor.model.predict_proba.return_value = np.array([
        [0.75, 0.25],
        [0.40, 0.60],
        [0.90, 0.10],
    ])

    result = mock_predictor.predict_probability(
        batch_input
    )

    assert result.shape == (3,)

    np.testing.assert_allclose(
        result,
        [0.25, 0.60, 0.10],
    )
    

# test default class in reversed order
def test_default_class_extraction(
    mock_predictor,
    valid_raw_input,
):
    mock_predictor.model.classes_ = np.array([1, 0])

    mock_predictor.model.predict_proba.return_value = np.array([
        [0.80, 0.20]
    ])

    result = mock_predictor.predict_probability(
        valid_raw_input
    )

    np.testing.assert_allclose(
        result,
        [0.80],
    )
    
   
# Test invalid customer input
# test Invalid input propagates correctly
def test_invalid_input_raises_validation_error(
    mock_predictor,
    valid_raw_input,
):
    invalid_input = valid_raw_input.copy()

    invalid_input["limit_bal"] = 0

    with pytest.raises(InputValidationError):
        mock_predictor.predict_probability(
            invalid_input
        )

    mock_predictor.model.predict_proba.assert_not_called()
    
    
# Test model inference failure 
# Model raises an exception
def test_model_prediction_failure(
    mock_predictor,
    valid_raw_input,
):
    mock_predictor.model.predict_proba.side_effect = (
        RuntimeError("XGBoost inference failed")
    )

    with pytest.raises(
        ModelPredictionError,
        match="Model probability prediction failed",
    ):
        mock_predictor.predict_probability(
            valid_raw_input
        )
        
        
# Test invalid probability outputs
# test Invalid output dimensions
def test_invalid_probability_dimensions(
    mock_predictor,
    valid_raw_input,
):
    mock_predictor.model.predict_proba.return_value = np.array([
        0.75, 0.25
    ])

    with pytest.raises(
        ModelPredictionError,
        match="two-dimensional",
    ):
        mock_predictor.predict_probability(
            valid_raw_input
        )
        
        
# test Incorrect prediction count
def test_prediction_count_mismatch(
    mock_predictor,
    valid_raw_input,
):
    mock_predictor.model.predict_proba.return_value = np.array([
        [0.75, 0.25],
        [0.40, 0.60],
    ])

    with pytest.raises(
        ModelPredictionError,
        match="Prediction count",
    ):
        mock_predictor.predict_probability(
            valid_raw_input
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
    mock_predictor,
    valid_raw_input,
    invalid_value,
):
    mock_predictor.model.predict_proba.return_value = np.array([
        [0.75, invalid_value]
    ])

    with pytest.raises(
        ModelPredictionError,
        match="non-finite",
    ):
        mock_predictor.predict_probability(
            valid_raw_input
        )
  
        
# test Probabilities outside the valid range
@pytest.mark.parametrize(
    "probabilities",
    [
        [[1.10, -0.10]],
        [[-0.20, 1.20]],
        [[0.50, 1.01]],
    ],
)
def test_probability_outside_valid_range(
    mock_predictor,
    valid_raw_input,
    probabilities,
):
    mock_predictor.model.predict_proba.return_value = np.array(
        probabilities
    )

    with pytest.raises(
        ModelPredictionError,
        match="outside",
    ):
        mock_predictor.predict_probability(
            valid_raw_input
        )
 
        
# Probabilities do not sum to one
def test_invalid_probability_sum(
    mock_predictor,
    valid_raw_input,
):
    mock_predictor.model.predict_proba.return_value = np.array([
        [0.40, 0.30]
    ])

    with pytest.raises(
        ModelPredictionError,
        match="sum to 1",
    ):
        mock_predictor.predict_probability(
            valid_raw_input
        )
        

# Test model class consistency
# test probability columns do not match classes
def test_probability_class_count_mismatch(
    mock_predictor,
    valid_raw_input,
):
    mock_predictor.model.classes_ = np.array([0, 1, 2])

    with pytest.raises(
        ModelPredictionError,
        match="Probability columns",
    ):
        mock_predictor.predict_probability(
            valid_raw_input
        )
        
# test Missing default class
def test_missing_positive_class(
    mock_predictor,
    valid_raw_input,
):
    mock_predictor.model.classes_ = np.array([0, 2])

    with pytest.raises(
        ModelPredictionError,
        match="Positive class 1",
    ):
        mock_predictor.predict_probability(
            valid_raw_input
        )
        
# test Duplicate default class
def test_duplicate_positive_class(
    mock_predictor,
    valid_raw_input,
):
    mock_predictor.model.classes_ = np.array([1, 1])

    with pytest.raises(
        ModelPredictionError,
        match="Positive class 1",
    ):
        mock_predictor.predict_probability(
            valid_raw_input
        )