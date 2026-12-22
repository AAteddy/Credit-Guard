from typing import Final

import pandas as pd
import numpy as np

from .features import (
    PROFILE_FEATURES,
    REPAYMENT_FEATURES,
    BILL_FEATURES,
    PAYMENT_FEATURES,
)

# ============================================================
# Raw Input Schema
# ============================================================

RAW_INPUT_FEATURES: Final[list[str]] = (
    PROFILE_FEATURES
    + REPAYMENT_FEATURES
    + BILL_FEATURES
    + PAYMENT_FEATURES
)

EXPECTED_RAW_FEATURE_COUNT: Final[int] = len(RAW_INPUT_FEATURES)


# ============================================================
# Custom Exceptions
# ============================================================

class InputValidationError(ValueError):
    """
    Raised when raw prediction input is invalid.
    """
    pass


def validate_input_structure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate the structure and columns of raw prediction input.

    Parameters
    ----------
    df : pd.DataFrame
        Raw customer data for prediction.

    Returns
    -------
    pd.DataFrame
        Validated DataFrame with columns in the expected order.

    Raises
    ------
    InputValidationError
        If the input structure or columns are invalid.
    """

    # 1. Validate input type.
    if not isinstance(df, pd.DataFrame):
        raise InputValidationError(
            f"Expected a pandas DataFrame, "
            f"got {type(df).__name__}."
        )

    # 2. Validate that the DataFrame is not empty.
    if df.empty:
        raise InputValidationError(
            "Input DataFrame must not be empty."
        )

    # 3. Validate duplicate column names.
    if df.columns.duplicated().any():
        duplicates = df.columns[
            df.columns.duplicated()
        ].tolist()

        raise InputValidationError(
            f"Duplicate input columns: {duplicates}"
        )

    # 4. Identify missing required features.
    missing_features = [
        feature
        for feature in RAW_INPUT_FEATURES
        if feature not in df.columns
    ]

    if missing_features:
        raise InputValidationError(
            f"Missing required features: {missing_features}"
        )

    # 5. Identify unexpected features.
    unexpected_features = [
        column
        for column in df.columns
        if column not in RAW_INPUT_FEATURES
    ]

    if unexpected_features:
        raise InputValidationError(
            f"Unexpected input features: {unexpected_features}"
        )

    # 6. Return columns in the expected order.
    return df.loc[:, RAW_INPUT_FEATURES].copy()



def validate_numeric_values(df: pd.DataFrame) -> None:
    """
    Validate values in a structurally validated raw input DataFrame.

    Reject non-numeric columns, booleans, missing values,
    and infinite values. Do not modify the input.
    """

    # 1. Require real-valued numeric columns.
    invalid_columns = [
        column
        for column in df.columns
        if (
            not pd.api.types.is_numeric_dtype(df[column])
            or pd.api.types.is_bool_dtype(df[column])
            or pd.api.types.is_complex_dtype(df[column])
        )
    ]

    if invalid_columns:
        raise InputValidationError(
            f"Expected numeric values in columns: {invalid_columns}"
        )

    # 2. Reject missing values, including None, NaN and pd.NA.
    missing_columns = df.columns[df.isna().any()].tolist()

    if missing_columns:
        raise InputValidationError(
            f"Missing values in columns: {missing_columns}"
        )

    # 3. Reject positive and negative infinity.
    infinite_columns = df.columns[
        np.isinf(df.to_numpy(dtype=float)).any(axis=0)
    ].tolist()

    if infinite_columns:
        raise InputValidationError(
            f"Infinite values in columns: {infinite_columns}"
        )