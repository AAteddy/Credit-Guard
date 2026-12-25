import pandas as pd
import pytest

from credit_risk.validation import (
    RAW_INPUT_FEATURES,
    InputValidationError,
    validate_input_structure,
    validate_numeric_values,
    validate_domain_values
)

from credit_risk.features import (
    PAYMENT_FEATURES,
    BILL_FEATURES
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
    


def test_valid_domain_values(valid_input):

    valid_input["age"] = 35
    valid_input["limit_bal"] = 50000
    valid_input["bill_amt1"] = -500
    valid_input["pay_0"] = -2
    valid_input["education"] = 0
    valid_input["marriage"] = 3

    validated_df = validate_input_structure(valid_input)

    validate_numeric_values(validated_df)

    validate_domain_values(validated_df)
    

@pytest.mark.parametrize(
    "column, value",
    [
        ("sex", 0),
        ("sex", 99),
        ("education", -1),
        ("education", 7),
        ("marriage", -1),
        ("marriage", 4),
        ("pay_0", -3),
        ("pay_2", 9),
        ("pay_3", 1.5),
    ],
)
def test_invalid_categorical_values(
    valid_input,
    column,
    value,
):

    valid_input[column] = value

    validated_df = validate_input_structure(valid_input)

    validate_numeric_values(validated_df)

    with pytest.raises(InputValidationError):
        validate_domain_values(validated_df)
        
        
        
@pytest.mark.parametrize(
    "age",
    [
        -15,
        0,
        25.5,
    ],
)
def test_invalid_age(valid_input, age):

    valid_input["age"] = age

    validated_df = validate_input_structure(valid_input)

    validate_numeric_values(validated_df)

    with pytest.raises(InputValidationError):
        validate_domain_values(validated_df)
        
 
        
@pytest.mark.parametrize(
    "limit",
    [
        -1000,
        0,
    ],
)
def test_invalid_credit_limit(valid_input, limit):

    valid_input["limit_bal"] = limit

    validated_df = validate_input_structure(valid_input)

    validate_numeric_values(validated_df)

    with pytest.raises(InputValidationError):
        validate_domain_values(validated_df)
        
        
        
@pytest.mark.parametrize(
    "column",
    PAYMENT_FEATURES,
)
def test_negative_payment_amount(valid_input, column):

    valid_input[column] = -500

    validated_df = validate_input_structure(valid_input)

    validate_numeric_values(validated_df)

    with pytest.raises(
        InputValidationError,
        match=column,
    ):
        validate_domain_values(validated_df)
        



@pytest.mark.parametrize(
    "column",
    BILL_FEATURES,
)
def test_negative_bill_amount_is_accepted(
    valid_input,
    column,
):

    valid_input[column] = -500

    validated_df = validate_input_structure(valid_input)

    validate_numeric_values(validated_df)

    validate_domain_values(validated_df)
    
    

@pytest.mark.parametrize(
    "column, value",
    [
        ("sex", 1),
        ("sex", 2),
        ("education", 0),
        ("education", 6),
        ("marriage", 0),
        ("marriage", 3),
        ("pay_0", -2),
        ("pay_0", 8),
        ("pay_5", 1),
        ("age", 21),
        ("limit_bal", 1),
        ("pay_amt1", 0),
    ],
)
def test_valid_domain_boundary_values(
    valid_input,
    column,
    value,
):

    valid_input[column] = value

    validated_df = validate_input_structure(valid_input)

    validate_numeric_values(validated_df)

    validate_domain_values(validated_df)