import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from credit_risk.drift.detector import (
    DriftDetector,
    DriftDetectionError,
)

from credit_risk.drift.reporter import (
    DriftReporter,
    DriftReportError,
)


BASELINE_PATH = Path(
    "monitoring/baselines/"
    "credit-risk-xgboost/1.0.0/reference.json"
)

DEFAULT_DATA_PATH = Path(
    "data/processed/drift/development_reference.csv"
)

REPORTS_ROOT = Path(
    "monitoring/reports"
)


def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Generate a credit risk drift report."
    )

    parser.add_argument(
        "--baseline",
        type=Path,
        default=BASELINE_PATH,
        help="Path to the reference baseline JSON file.",
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the current monitoring dataset CSV.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPORTS_ROOT,
        help="Root directory for generated reports.",
    )

    return parser.parse_args()


def main():

    args = parse_arguments()

    try:
        print("Loading reference baseline...")

        detector = DriftDetector.from_file(
            args.baseline
        )

        print("Loading monitoring dataset...")

        current_data = pd.read_csv(
            args.input
        )

        print("Running drift detection...")

        detection_result = detector.detect(
            current_data
        )

        print("Generating drift report...")

        report = DriftReporter.generate(
            detection_result
        )

        # Generate a timestamp-based filename.
        timestamp = datetime.now(
            timezone.utc
        ).strftime(
            "%Y%m%dT%H%M%S_%fZ"
        )

        # Organize reports by model name and version.
        report_directory = (
            args.output_dir
            / report["model_name"]
            / report["model_version"]
        )

        output_path = (
            report_directory
            / f"drift_report_{timestamp}.json"
        )

        saved_path = DriftReporter.save(
            report,
            output_path,
        )

        DriftReporter.print_summary(
            report
        )

        print("\nReport saved successfully:")
        print(saved_path)

    except (
        DriftDetectionError,
        DriftReportError,
        OSError,
        ValueError,
    ) as exc:

        print(f"Drift reporting failed: {exc}")

        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()