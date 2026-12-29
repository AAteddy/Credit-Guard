from typing import Any

import pandas as pd
import numpy as np


CATEGORICAL_FEATURES = {
    "sex",
    "education",
    "marriage",
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
}


def calculate_categorical_baseline(
    series: pd.Series,
) -> dict[str, Any]:
    """
    Calculate category frequencies for a reference feature.
    """

    counts = series.value_counts(
        dropna=False,
        normalize=True,
    )

    return {
        "type": "categorical",
        "sample_count": int(len(series)),
        "missing_count": int(series.isna().sum()),
        "category_proportions": {
            str(category): float(proportion)
            for category, proportion in counts.items()
        },
    }


def calculate_numerical_baseline(
    series: pd.Series,
    n_bins: int = 10,
) -> dict[str, Any]:
    """
    Calculate numerical reference statistics,
    bucket boundaries and bucket proportions.
    """
    
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    clean_series = pd.to_numeric(
        series,
        errors="raise",
    ).dropna()

    if clean_series.empty:
        raise ValueError(
            f"Feature '{series.name}' has no valid values."
        )

    quantiles = clean_series.quantile(
        [i / n_bins for i in range(1, n_bins)]
    )

    # Duplicate boundaries can occur when a feature
    # contains many identical values.
    bin_boundaries = sorted(
        set(float(value) for value in quantiles)
    )
    
    # Assign observations to reference buckets.
    # right=True means values equal to a boundary
    # belong to the lower bucket.
    
    bucket_indices = np.searchsorted(
        bin_boundaries,
        clean_series.to_numpy(),
        side="left",
    )

    bucket_counts = np.bincount(
        bucket_indices,
        minlength=len(bin_boundaries) + 1,
    )

    bin_proportions = (
        bucket_counts / len(clean_series)
    ).tolist()

    return {
        "type": "numerical",
        "sample_count": int(len(series)),
        "missing_count": int(series.isna().sum()),
        "mean": float(clean_series.mean()),
        "std": float(clean_series.std(ddof=0)),
        "min": float(clean_series.min()),
        "max": float(clean_series.max()),
        "bin_boundaries": bin_boundaries,
        "bin_proportions": bin_proportions
    }


def build_reference_baseline(
    df: pd.DataFrame,
    model_name: str,
    model_version: str,
) -> dict[str, Any]:
    """
    Build a reference baseline from model input features.
    """

    if df.empty:
        raise ValueError("Reference dataset is empty.")

    feature_statistics = {}

    for feature in df.columns:

        if feature in CATEGORICAL_FEATURES:
            statistics = calculate_categorical_baseline(
                df[feature]
            )
        else:
            statistics = calculate_numerical_baseline(
                df[feature]
            )

        feature_statistics[feature] = statistics

    return {
        "model_name": model_name,
        "model_version": model_version,
        "reference_records": int(len(df)),
        "feature_count": int(len(df.columns)),
        "features": feature_statistics,
    }