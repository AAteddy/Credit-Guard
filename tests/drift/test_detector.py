
import pytest
import pandas as pd

from credit_risk.drift.detector import (
    DriftDetector,
    DriftDetectionError,
)


@pytest.fixture
def reference_baseline():

    return {
        "model_name": "credit-risk-xgboost",
        "model_version": "1.0.0",
        "reference_records": 100,
        "feature_count": 2,
        "features": {
            "limit_bal": {
                "type": "numerical",
                "sample_count": 100,
                "missing_count": 0,
                "mean": 50000.0,
                "std": 10000.0,
                "min": 10000.0,
                "max": 100000.0,
                "bin_boundaries": [30000.0, 60000.0],
                "bin_proportions": [0.3, 0.4, 0.3],
            },
            "education": {
                "type": "categorical",
                "sample_count": 100,
                "missing_count": 0,
                "category_proportions": {
                    "1": 0.3,
                    "2": 0.5,
                    "3": 0.2,
                },
            },
        },
    }


@pytest.fixture
def detector(reference_baseline):

    return DriftDetector(reference_baseline)


def test_detector_initialization(detector):

    assert detector.model_name == "credit-risk-xgboost"
    assert detector.model_version == "1.0.0"

    assert len(detector.features) == 2


def test_identical_distribution_is_stable(detector):

    current_data = pd.DataFrame(
        {
            "limit_bal": (
                [20000] * 30
                + [45000] * 40
                + [80000] * 30
            ),
            "education": (
                ["1"] * 30
                + ["2"] * 50
                + ["3"] * 20
            ),
        }
    )

    report = detector.detect(current_data)

    assert report["current_records"] == 100
    assert report["feature_count"] == 2

    assert report["summary"]["stable"] == 2
    assert report["summary"]["moderate"] == 0
    assert report["summary"]["significant"] == 0

    assert report["features"]["limit_bal"]["psi"] == pytest.approx(
        0.0,
        abs=1e-8,
    )


def test_numerical_drift_is_detected(detector):

    current_data = pd.DataFrame(
        {
            "limit_bal": [90000] * 100,
            "education": (
                ["1"] * 30
                + ["2"] * 50
                + ["3"] * 20
            ),
        }
    )

    report = detector.detect(current_data)

    result = report["features"]["limit_bal"]

    assert result["psi"] > 0
    assert result["status"] == "significant"


def test_categorical_drift_is_detected(detector):

    current_data = pd.DataFrame(
        {
            "limit_bal": (
                [20000] * 30
                + [45000] * 40
                + [80000] * 30
            ),
            "education": ["1"] * 100,
        }
    )

    report = detector.detect(current_data)

    result = report["features"]["education"]

    assert result["psi"] > 0
    assert result["status"] == "significant"


def test_unseen_categories_are_handled(detector):

    current_data = pd.DataFrame(
        {
            "limit_bal": (
                [20000] * 30
                + [45000] * 40
                + [80000] * 30
            ),
            "education": (
                ["1"] * 50
                + ["2"] * 30
                + ["99"] * 20
            ),
        }
    )

    report = detector.detect(current_data)

    result = report["features"]["education"]

    assert result["psi"] > 0
    assert result["status"] == "significant"


def test_missing_values_are_included_in_drift(detector):

    current_data = pd.DataFrame(
        {
            "limit_bal": (
                [None] * 50
                + [45000] * 50
            ),
            "education": (
                ["1"] * 30
                + ["2"] * 50
                + ["3"] * 20
            ),
        }
    )

    report = detector.detect(current_data)

    result = report["features"]["limit_bal"]

    assert result["current_missing_rate"] == pytest.approx(0.5)
    assert result["psi"] > 0
    assert result["status"] == "significant"


def test_empty_production_batch_is_rejected(detector):

    current_data = pd.DataFrame(
        columns=["limit_bal", "education"]
    )

    with pytest.raises(DriftDetectionError):
        detector.detect(current_data)


def test_missing_feature_is_rejected(detector):

    current_data = pd.DataFrame(
        {
            "limit_bal": [50000],
        }
    )

    with pytest.raises(DriftDetectionError):
        detector.detect(current_data)


def test_unexpected_feature_is_rejected(detector):

    current_data = pd.DataFrame(
        {
            "limit_bal": [50000],
            "education": ["2"],
            "unexpected_feature": [100],
        }
    )

    with pytest.raises(DriftDetectionError):
        detector.detect(current_data)


def test_invalid_numerical_values_are_rejected(detector):

    current_data = pd.DataFrame(
        {
            "limit_bal": ["invalid"],
            "education": ["2"],
        }
    )

    with pytest.raises((DriftDetectionError, ValueError)):
        detector.detect(current_data)


def test_report_contains_expected_metadata(detector):

    current_data = pd.DataFrame(
        {
            "limit_bal": [50000],
            "education": ["2"],
        }
    )

    report = detector.detect(current_data)

    assert report["model_name"] == "credit-risk-xgboost"
    assert report["model_version"] == "1.0.0"
    assert report["reference_records"] == 100
    assert report["current_records"] == 1

    assert "summary" in report
    assert "features" in report


def test_categorical_reference_and_current_buckets_align(detector):

    current_data = pd.DataFrame(
        {
            "limit_bal": [20000, 45000, 80000],
            "education": ["1", "2", "99"],
        }
    )

    report = detector.detect(current_data)

    result = report["features"]["education"]

    labels = result["bucket_labels"]
    reference = result["reference_distribution"]
    current = result["current_distribution"]

    assert len(labels) == len(reference) == len(current)

    unseen_index = labels.index(
        detector.UNSEEN_CATEGORY
    )

    assert reference[unseen_index] == pytest.approx(0.0)

    assert current[unseen_index] == pytest.approx(
        1 / 3
    )

    assert sum(reference) == pytest.approx(1.0)
    assert sum(current) == pytest.approx(1.0)