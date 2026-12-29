import argparse
import json

from pathlib import Path

import pandas as pd

from credit_risk.drift.baseline import (
    build_reference_baseline,
)

from credit_risk.config import (
    MODEL_NAME,
    MODEL_VERSION
)


# MODEL_NAME = "credit-risk-xgboost"
# MODEL_VERSION = "1.0.0"

TARGET_COLUMN = "default_payment_next_month"

RAW_FEATURES = [
    "limit_bal",
    "sex",
    "education",
    "marriage",
    "age",
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "bill_amt1",
    "bill_amt2",
    "bill_amt3",
    "bill_amt4",
    "bill_amt5",
    "bill_amt6",
    "pay_amt1",
    "pay_amt2",
    "pay_amt3",
    "pay_amt4",
    "pay_amt5",
    "pay_amt6",
]


def main():

    parser = argparse.ArgumentParser(
        description="Generate a Credit Guard drift baseline."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the reference development dataset CSV.",
    )

    parser.add_argument(
        "--output",
        default=(
            "monitoring/baselines/"
            "credit-risk-xgboost/1.0.0/reference.json"
        ),
        help="Path to the generated baseline artifact.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Reference dataset not found: {input_path}"
        )

    print("Loading reference dataset...")

    df = pd.read_csv(input_path)
    df.columns = df.columns.str.lower().str.replace(' ', '_')

    missing_features = [
        feature
        for feature in RAW_FEATURES
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Explicitly select input features.
    # This excludes target labels and identifiers.
    reference_df = df[RAW_FEATURES].copy()

    print(f"Reference records: {len(reference_df)}")
    print(f"Reference features: {len(reference_df.columns)}")

    baseline = build_reference_baseline(
        df=reference_df,
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            baseline,
            file,
            indent=2,
            allow_nan=False,
        )

    print("\nBaseline generated successfully.")
    print(f"Model: {MODEL_NAME}")
    print(f"Version: {MODEL_VERSION}")
    print(f"Records: {len(reference_df)}")
    print(f"Features: {len(reference_df.columns)}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()