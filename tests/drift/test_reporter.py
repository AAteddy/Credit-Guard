import json
from copy import deepcopy
from datetime import datetime

import pytest

from credit_risk.drift.reporter import (
    DriftReporter,
    DriftReportError,
)


@pytest.fixture
def detection_result():

    return {
        "model_name": "credit-risk-xgboost",
        "model_version": "1.0.0",
        "reference_records": 24000,
        "current_records": 1000,
        "feature_count": 2,
        "summary": {
            "stable": 2,
            "moderate": 0,
            "significant": 0,
        },
        "features": {
            "limit_bal": {
                "type": "numerical",
                "psi": 0.02,
                "status": "stable",
                "reference_missing_rate": 0.0,
                "current_missing_rate": 0.0,
                "reference_distribution": [0.5, 0.5, 0.0],
                "current_distribution": [0.6, 0.4, 0.0],
                "bucket_labels": [
                    "bin_0",
                    "bin_1",
                    "missing",
                ],
            },
            "education": {
                "type": "categorical",
                "psi": 0.01,
                "status": "stable",
                "reference_missing_rate": 0.0,
                "current_missing_rate": 0.0,
                "reference_distribution": [
                    0.5, 0.5, 0.0, 0.0
                ],
                "current_distribution": [
                    0.55, 0.45, 0.0, 0.0
                ],
                "bucket_labels": [
                    "1",
                    "2",
                    "__UNSEEN_CATEGORY__",
                    "missing",
                ],
            },
        },
    }


def test_generate_report(detection_result):

    report = DriftReporter.generate(
        detection_result
    )

    assert report["model_name"] == "credit-risk-xgboost"
    assert report["model_version"] == "1.0.0"

    assert report["reference_records"] == 24000
    assert report["current_records"] == 1000

    assert report["feature_count"] == 2

    assert report["overall_status"] == "stable"

    assert report["max_psi"] == pytest.approx(0.02)

    assert "generated_at" in report


def test_report_timestamp_is_utc(detection_result):

    report = DriftReporter.generate(
        detection_result
    )

    timestamp = datetime.fromisoformat(
        report["generated_at"]
    )

    assert timestamp.utcoffset() is not None

    assert timestamp.utcoffset().total_seconds() == 0


def test_moderate_overall_status(detection_result):

    detection_result["features"]["limit_bal"].update({
        "psi": 0.15,
        "status": "moderate",
    })

    detection_result["summary"] = {
        "stable": 1,
        "moderate": 1,
        "significant": 0,
    }

    report = DriftReporter.generate(
        detection_result
    )

    assert report["overall_status"] == "moderate"
    assert report["max_psi"] == pytest.approx(0.15)


def test_significant_overall_status(detection_result):

    detection_result["features"]["limit_bal"].update({
        "psi": 0.30,
        "status": "significant",
    })

    detection_result["features"]["education"].update({
        "psi": 0.15,
        "status": "moderate",
    })

    detection_result["summary"] = {
        "stable": 0,
        "moderate": 1,
        "significant": 1,
    }

    report = DriftReporter.generate(
        detection_result
    )

    assert report["overall_status"] == "significant"
    assert report["max_psi"] == pytest.approx(0.30)


def test_report_does_not_modify_detector_result(
    detection_result,
):

    original = deepcopy(detection_result)

    report = DriftReporter.generate(
        detection_result
    )

    report["features"]["limit_bal"]["psi"] = 0.99

    assert detection_result == original


def test_save_report(
    detection_result,
    tmp_path,
):

    report = DriftReporter.generate(
        detection_result
    )

    output_path = (
        tmp_path
        / "reports"
        / "test_report.json"
    )

    saved_path = DriftReporter.save(
        report,
        output_path,
    )

    assert saved_path.exists()

    with saved_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        loaded_report = json.load(file)

    assert loaded_report == report


def test_save_creates_parent_directories(
    detection_result,
    tmp_path,
):

    report = DriftReporter.generate(
        detection_result
    )

    output_path = (
        tmp_path
        / "credit-risk-xgboost"
        / "1.0.0"
        / "report.json"
    )

    DriftReporter.save(
        report,
        output_path,
    )

    assert output_path.exists()


def test_invalid_detection_result():

    with pytest.raises(
        DriftReportError,
        match="must be a dictionary",
    ):

        DriftReporter.generate(None)


def test_missing_required_fields():

    with pytest.raises(
        DriftReportError,
        match="Missing detection result fields",
    ):

        DriftReporter.generate({
            "model_name": "credit-risk-xgboost",
        })


def test_invalid_feature_status(detection_result):

    detection_result["features"]["limit_bal"][
        "status"
    ] = "unknown"

    with pytest.raises(
        DriftReportError,
        match="Invalid drift status",
    ):

        DriftReporter.generate(
            detection_result
        )


def test_inconsistent_summary(detection_result):

    detection_result["summary"]["stable"] = 1

    with pytest.raises(
        DriftReportError,
        match="summary does not match",
    ):

        DriftReporter.generate(
            detection_result
        )


def test_inconsistent_feature_count(detection_result):

    detection_result["feature_count"] = 99

    with pytest.raises(
        DriftReportError,
        match="Feature count does not match",
    ):

        DriftReporter.generate(
            detection_result
        )


def test_print_summary(
    detection_result,
    capsys,
):

    report = DriftReporter.generate(
        detection_result
    )

    DriftReporter.print_summary(
        report
    )

    captured = capsys.readouterr()

    assert "credit-risk-xgboost" in captured.out
    assert "Overall status: stable" in captured.out
    assert "Maximum PSI:" in captured.out
    assert "limit_bal" in captured.out


def test_save_rejects_non_finite_values(
    detection_result,
    tmp_path,
):

    report = DriftReporter.generate(
        detection_result
    )

    report["max_psi"] = float("nan")

    output_path = tmp_path / "invalid_report.json"

    with pytest.raises(
        DriftReportError,
        match="Unable to save drift report",
    ):

        DriftReporter.save(
            report,
            output_path,
        )

    assert not output_path.exists()