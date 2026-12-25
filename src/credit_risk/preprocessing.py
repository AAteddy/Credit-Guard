import numpy as np
import pandas as pd

from .features import build_features
from .validation import (
    validate_input_structure,
    validate_numeric_values,
    validate_domain_values,
)

class FeaturePreparationError(RuntimeError):
    """Raised when model feature preparation fails."""
    
    
def prepare_model_features(
    df: pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    """
    Validate raw banking input and prepare the model
    features in the exact order required by the model.

    Parameters
    ----------
    df : pd.DataFrame
        Raw banking input data.

    feature_names : list[str]
        Ordered feature names from the model manifest.

    Returns
    -------
    pd.DataFrame
        Model-ready feature matrix.
    """

    # Step 1: Validate raw input
    validated_df = validate_input_structure(df)

    validate_numeric_values(validated_df)

    validate_domain_values(validated_df)

    # Step 2: Validate model feature configuration
    if not feature_names:
        raise FeaturePreparationError(
            "Model feature list cannot be empty."
        )

    if len(feature_names) != len(set(feature_names)):
        raise FeaturePreparationError(
            "Model feature list contains duplicates."
        )

    # Step 3: Generate engineered features
    engineered_df = build_features(validated_df)

    # Step 4: Verify required model features
    missing_features = [
        feature
        for feature in feature_names
        if feature not in engineered_df.columns
    ]

    if missing_features:
        raise FeaturePreparationError(
            f"Missing model features: {missing_features}"
        )

    # Step 5: Select features in training order
    model_df = engineered_df.loc[:, feature_names].copy()

    # Step 6: Validate final feature matrix
    if model_df.isna().any().any():
        raise FeaturePreparationError(
            "Prepared model features contain missing values."
        )

    if not np.isfinite(
        model_df.to_numpy(dtype=float)
    ).all():
        raise FeaturePreparationError(
            "Prepared model features contain infinite values."
        )

    return model_df