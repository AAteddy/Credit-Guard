import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class DriftReportError(RuntimeError):
    """Raised when drift report generation or saving fails."""


class DriftReporter:
    """
    Generates and persists structured drift monitoring reports.
    """

    VALID_STATUSES = (
        "stable",
        "moderate",
        "significant",
    )

    @classmethod
    def _overall_status(
        cls,
        summary: dict[str, int],
    ) -> str:
        """
        Determine overall drift status using the highest severity.
        """

        if summary.get("significant", 0) > 0:
            return "significant"

        if summary.get("moderate", 0) > 0:
            return "moderate"

        return "stable"

    @classmethod
    def generate(
        cls,
        detection_result: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Convert a detector result into a timestamped drift report.
        """

        if not isinstance(detection_result, dict):
            raise DriftReportError(
                "Detection result must be a dictionary."
            )

        required_fields = {
            "model_name",
            "model_version",
            "reference_records",
            "current_records",
            "feature_count",
            "summary",
            "features",
        }

        missing_fields = (
            required_fields - detection_result.keys()
        )

        if missing_fields:
            raise DriftReportError(
                f"Missing detection result fields: "
                f"{sorted(missing_fields)}"
            )

        summary = detection_result["summary"]
        features = detection_result["features"]

        if not isinstance(summary, dict):
            raise DriftReportError(
                "Drift summary must be a dictionary."
            )

        if not isinstance(features, dict) or not features:
            raise DriftReportError(
                "Feature results must be a non-empty dictionary."
            )

        # Validate summary counts against feature results.
        expected_summary = {
            status: 0
            for status in cls.VALID_STATUSES
        }

        for feature_name, result in features.items():

            if not isinstance(result, dict):
                raise DriftReportError(
                    f"Invalid result for feature '{feature_name}'."
                )

            status = result.get("status")

            if status not in cls.VALID_STATUSES:
                raise DriftReportError(
                    f"Invalid drift status for '{feature_name}': "
                    f"{status}"
                )

            expected_summary[status] += 1

        if summary != expected_summary:
            raise DriftReportError(
                "Drift summary does not match feature results."
            )

        if detection_result["feature_count"] != len(features):
            raise DriftReportError(
                "Feature count does not match feature results."
            )

        # Copy the detector output to avoid modifying the original.
        report = deepcopy(detection_result)

        report["generated_at"] = (
            datetime.now(timezone.utc).isoformat()
        )

        report["overall_status"] = cls._overall_status(
            summary
        )

        report["max_psi"] = max(
            result["psi"]
            for result in features.values()
        )

        return report

    @staticmethod
    def save(
        report: dict[str, Any],
        output_path: str | Path,
    ) -> Path:
        """
        Save a drift report as a JSON file.
        """

        output_path = Path(output_path)

        try:
            # Serialize before opening the destination file.
            content = json.dumps(
                report,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_path.write_text(
                content,
                encoding="utf-8",
            )

        except (OSError, TypeError, ValueError) as exc:
            raise DriftReportError(
                f"Unable to save drift report: {exc}"
            ) from exc

        return output_path

    @staticmethod
    def print_summary(
        report: dict[str, Any],
    ) -> None:
        """
        Print a human-readable drift report.
        """

        print("\nDrift monitoring report")
        print("=======================")

        print("Model:", report["model_name"])
        print("Version:", report["model_version"])
        print("Generated at:", report["generated_at"])

        print(
            "Reference records:",
            report["reference_records"],
        )

        print(
            "Current records:",
            report["current_records"],
        )

        print("Feature count:", report["feature_count"])
        print("Overall status:", report["overall_status"])
        print(f"Maximum PSI: {report['max_psi']:.6f}")

        print("\nDrift classification")
        print("--------------------")

        for status, count in report["summary"].items():
            print(f"{status}: {count}")

        print("\nFeature-level results")
        print("---------------------")

        for name, result in report["features"].items():

            print(
                f"{name:30} "
                f"PSI: {result['psi']:.6f} "
                f"Status: {result['status']}"
            )