import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.preprocessing import (
    prepare_model_features,
    FeaturePreparationError,
)

from credit_risk.validation import (
    RAW_INPUT_FEATURES,
    InputValidationError,
)


@pytest.fixture
def valid_raw_input():
    """Create a valid raw customer input."""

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
def feature_names():
    """Load the expected feature order from the manifest."""

    manifest_path = (
        Path(__file__).resolve().parents[1]
        / "models"
        / "credit-risk-xgboost"
        / "1.0.0"
        / "manifest.json"
    )

    with open(manifest_path, "r") as file:
        manifest = json.load(file)

    return manifest["features"]["feature_names"]



# test valid input
def test_prepare_model_features_success(
    valid_raw_input,
    feature_names,
):
    result = prepare_model_features(
        valid_raw_input,
        feature_names,
    )

    assert isinstance(result, pd.DataFrame)

    assert result.shape == (1, 40)
    
    
# test correct feature ordering
def test_feature_order_matches_manifest(
    valid_raw_input,
    feature_names,
):
    result = prepare_model_features(
        valid_raw_input,
        feature_names,
    )

    assert result.columns.tolist() == feature_names
    
    
# test for missing values
def test_prepared_features_have_no_missing_values(
    valid_raw_input,
    feature_names,
):
    result = prepare_model_features(
        valid_raw_input,
        feature_names,
    )

    assert not result.isna().any().any()
    
    
# test all values are finite
def test_prepared_features_are_finite(
    valid_raw_input,
    feature_names,
):
    result = prepare_model_features(
        valid_raw_input,
        feature_names,
    )

    assert np.isfinite(
        result.to_numpy(dtype=float)
    ).all()
    
    
# test intermediate feature excluded
def test_intermediate_feature_is_excluded(
    valid_raw_input,
    feature_names,
):
    result = prepare_model_features(
        valid_raw_input,
        feature_names,
    )

    assert "payment_coverage_ratio" not in result.columns

    assert "log_payment_coverage_ratio" in result.columns
    
    
# test input immutability
def test_raw_input_is_not_modified(
    valid_raw_input,
    feature_names,
):
    original_input = valid_raw_input.copy(deep=True)

    prepare_model_features(
        valid_raw_input,
        feature_names,
    )

    pd.testing.assert_frame_equal(
        valid_raw_input,
        original_input,
    )
    
    
# test for invalid feature configuration
# test for empty feature names
def test_empty_feature_names_raise_error(
    valid_raw_input,
):
    with pytest.raises(
        FeaturePreparationError,
        match="(?i)empty",
    ):
        prepare_model_features(
            valid_raw_input,
            [],
        )
        
        
# test for duplicate feature names
def test_duplicate_feature_names_raise_error(
    valid_raw_input,
    feature_names,
):
    duplicated_features = feature_names + [
        feature_names[0]
    ]

    with pytest.raises(FeaturePreparationError):
        prepare_model_features(
            valid_raw_input,
            duplicated_features,
        )
        

# test for unknown feature names
def test_unknown_feature_raises_error(
    valid_raw_input,
    feature_names,
):
    invalid_features = feature_names + [
        "unknown_feature"
    ]

    with pytest.raises(
        FeaturePreparationError,
        match="unknown_feature",
    ):
        prepare_model_features(
            valid_raw_input,
            invalid_features,
        )
        

# Test raw input validation integration
# test for missing required raw feature
def test_missing_raw_feature_raises_error(
    valid_raw_input,
    feature_names,
):
    invalid_input = valid_raw_input.drop(
        columns=["age"]
    )

    with pytest.raises(InputValidationError):
        prepare_model_features(
            invalid_input,
            feature_names,
        )
        
        
# test for invalid credit limit
def test_invalid_credit_limit_raises_error(
    valid_raw_input,
    feature_names,
):
    invalid_input = valid_raw_input.copy()

    invalid_input["limit_bal"] = 0

    with pytest.raises(InputValidationError):
        prepare_model_features(
            invalid_input,
            feature_names,
        )
        
# test for invalid repayment status
def test_invalid_repayment_status_raises_error(
    valid_raw_input,
    feature_names,
):
    invalid_input = valid_raw_input.copy()

    invalid_input["pay_0"] = 99

    with pytest.raises(InputValidationError):
        prepare_model_features(
            invalid_input,
            feature_names,
        )
        
# test for Non-numeric input
def test_non_numeric_input_raises_error(
    valid_raw_input,
    feature_names,
):
    invalid_input = valid_raw_input.copy()

    invalid_input["age"] = "invalid"

    with pytest.raises(InputValidationError):
        prepare_model_features(
            invalid_input,
            feature_names,
        )
        
        
# Test financial edge cases
# test for negative bill amounts
def test_negative_bill_amount_is_supported(
    valid_raw_input,
    feature_names,
):
    input_df = valid_raw_input.copy()

    input_df["bill_amt1"] = -500

    result = prepare_model_features(
        input_df,
        feature_names,
    )

    assert result.loc[0, "bill_amt1"] == -500

    assert not result.isna().any().any()
    
    
# test for Zero bill history
def test_zero_bill_history_is_supported(
    valid_raw_input,
    feature_names,
):
    input_df = valid_raw_input.copy()

    bill_columns = [
        "bill_amt1",
        "bill_amt2",
        "bill_amt3",
        "bill_amt4",
        "bill_amt5",
        "bill_amt6",
    ]

    input_df[bill_columns] = 0

    result = prepare_model_features(
        input_df,
        feature_names,
    )

    assert result.shape == (1, 40)

    assert not result.isna().any().any()

    assert np.isfinite(
        result.to_numpy(dtype=float)
    ).all()