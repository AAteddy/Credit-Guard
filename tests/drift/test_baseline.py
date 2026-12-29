import pandas as pd
import pytest

from credit_risk.drift.baseline import (
    build_reference_baseline,
    calculate_categorical_baseline,
    calculate_numerical_baseline,
)


def test_categorical_baseline():

    series = pd.Series(
        [1, 1, 1, 2],
        name="sex",
    )

    result = calculate_categorical_baseline(series)

    assert result["type"] == "categorical"
    assert result["sample_count"] == 4

    assert result["category_proportions"]["1"] == 0.75
    assert result["category_proportions"]["2"] == 0.25


def test_numerical_baseline():

    series = pd.Series(
        [10, 20, 30, 40, 50],
        name="limit_bal",
    )

    result = calculate_numerical_baseline(series)

    assert result["type"] == "numerical"
    assert result["sample_count"] == 5
    assert result["mean"] == 30.0
    assert result["min"] == 10.0
    assert result["max"] == 50.0

    assert len(result["bin_boundaries"]) > 0


def test_empty_reference_dataset():

    df = pd.DataFrame()

    with pytest.raises(
        ValueError,
        match="Reference dataset is empty",
    ):

        build_reference_baseline(
            df=df,
            model_name="credit-risk-xgboost",
            model_version="1.0.0",
        )


def test_numerical_feature_with_no_valid_values():

    series = pd.Series(
        [None, None],
        name="limit_bal",
    )

    with pytest.raises(
        ValueError,
        match="has no valid values",
    ):

        calculate_numerical_baseline(series)


def test_reference_baseline_metadata():

    df = pd.DataFrame({
        "sex": [1, 2, 1, 2],
        "age": [25, 30, 35, 40],
        "limit_bal": [
            10000,
            20000,
            30000,
            40000,
        ],
    })

    result = build_reference_baseline(
        df=df,
        model_name="credit-risk-xgboost",
        model_version="1.0.0",
    )

    assert result["model_name"] == "credit-risk-xgboost"
    assert result["model_version"] == "1.0.0"

    assert result["reference_records"] == 4
    assert result["feature_count"] == 3

    assert result["features"]["sex"]["type"] == "categorical"
    assert result["features"]["age"]["type"] == "numerical"


def test_constant_numerical_feature():

    series = pd.Series(
        [100, 100, 100, 100],
        name="limit_bal",
    )

    result = calculate_numerical_baseline(series)

    assert result["mean"] == 100.0
    assert result["std"] == 0.0
    assert result["bin_boundaries"] == [100.0]
    
    
def test_numerical_bucket_proportions():

    series = pd.Series(
        [10, 20, 30, 40, 50],
        name="limit_bal",
    )

    result = calculate_numerical_baseline(
        series,
        n_bins=2,
    )

    assert result["bin_boundaries"] == [30.0]

    assert result["bin_proportions"] == [
        0.6,
        0.4,
    ]


def test_constant_feature_bucket_proportions():

    series = pd.Series(
        [100, 100, 100, 100],
        name="limit_bal",
    )

    result = calculate_numerical_baseline(series)

    assert result["bin_boundaries"] == [100.0]

    assert result["bin_proportions"] == [
        1.0,
        0.0,
    ]


def test_bucket_proportions_sum_to_one():

    series = pd.Series(
        [10, 20, 30, 40, 50, 60],
        name="limit_bal",
    )

    result = calculate_numerical_baseline(series)

    assert sum(
        result["bin_proportions"]
    ) == pytest.approx(1.0)