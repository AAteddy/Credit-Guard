import pandas as pd
import pytest

from credit_risk.validation import (
    RAW_INPUT_FEATURES,
    InputValidationError,
    validate_input_structure,
    validate_numeric_values
)

@pytest.fixture
def valid_input():
    """Create a valid raw input DataFrame."""
    
    return pd.DataFrame([
        {
            feature: 1
            for feature in RAW_INPUT_FEATURES
        }
    ])
    

def test_valid_numeric_values(valid_input):
    
    valid_input["bill_amt1"] = -500
    valid_input["pay_0"] = -1
    
    validated_df = validate_input_structure(valid_input)
    
    validate_numeric_values(validated_df)
    

@pytest.mark.parametrize(
    "column, value",
    [
        ("age", "unknown"),
        ("age", True),
        ("limit_bal", float("nan")),
        ("bill_amt1", float("inf")),
        ("bill_amt1", float("-inf")),
    ],
    ids=[
        "non_numeric",
        "boolean",
        "missing_value",
        "positive_infinity",
        "negative_infinity",
    ],
)

def test_invalid_numeric_values(valid_input, column, value):

    valid_input[column] = [value]

    validated_df = validate_input_structure(valid_input)

    with pytest.raises(InputValidationError):
        validate_numeric_values(validated_df)
        

def test_missing_required_column(valid_input):

    invalid_input = valid_input.drop(
        columns=["age"]
    )

    with pytest.raises(
        InputValidationError,
        match="age"
    ):
        validate_input_structure(invalid_input)
        

def test_unexpected_column(valid_input):

    valid_input["default_payment_next_month"] = 1

    with pytest.raises(InputValidationError):
        validate_input_structure(valid_input)
        

def test_empty_input(valid_input):

    empty_input = valid_input.iloc[0:0]

    with pytest.raises(InputValidationError):
        validate_input_structure(empty_input)
        
        
def test_feature_ordering(valid_input):

    reversed_input = valid_input[
        list(reversed(RAW_INPUT_FEATURES))
    ]

    validated_df = validate_input_structure(reversed_input)

    assert validated_df.columns.tolist() == RAW_INPUT_FEATURES
    
    
def test_validation_does_not_modify_input(valid_input):

    original_input = valid_input.copy(deep=True)

    validated_df = validate_input_structure(valid_input)

    validate_numeric_values(validated_df)

    pd.testing.assert_frame_equal(
        valid_input,
        original_input
    )