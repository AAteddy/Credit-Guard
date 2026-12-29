
from pathlib import Path

import pandas as pd

from credit_risk.drift.detector import DriftDetector


BASELINE_PATH = Path(
    "monitoring/baselines/"
    "credit-risk-xgboost/1.0.0/reference.json"
)

REFERENCE_DATA_PATH = Path(
    "data/processed/drift/development_reference.csv"
)


def main():

    print("Loading reference baseline...")

    detector = DriftDetector.from_file(
        BASELINE_PATH
    )

    print("Loading reference dataset...")

    reference_data = pd.read_csv(
        REFERENCE_DATA_PATH
    )

    print("Running drift detection...")

    report = detector.detect(reference_data)

    print("\nDrift detection summary")
    print("-----------------------")

    print("Model:", report["model_name"])
    print("Version:", report["model_version"])
    print("Reference records:", report["reference_records"])
    print("Current records:", report["current_records"])
    print("Feature count:", report["feature_count"])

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


if __name__ == "__main__":
    main()
