
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .psi import calculate_psi, classify_drift


class DriftDetectionError(RuntimeError):
    """Raised when drift detection cannot be completed."""


class DriftDetector:
    """
    Compares incoming production data against a reference baseline.

    Supports numerical and categorical features.

    Missing values are represented as an additional PSI bucket.
    Unseen categorical values are grouped into an additional bucket.
    """

    UNSEEN_CATEGORY = "__UNSEEN_CATEGORY__"

    def __init__(self, reference_baseline: dict[str, Any]):
        self.baseline = reference_baseline

        self.model_name = reference_baseline.get("model_name")
        self.model_version = reference_baseline.get("model_version")

        self.reference_records = reference_baseline.get(
            "reference_records"
        )

        self.features = reference_baseline.get("features")

        if not isinstance(self.features, dict) or not self.features:
            raise DriftDetectionError(
                "Reference baseline must contain a non-empty "
                "'features' dictionary."
            )

        if not isinstance(self.reference_records, int) or (
            self.reference_records <= 0
        ):
            raise DriftDetectionError(
                "Reference baseline has an invalid record count."
            )

        self._validate_baseline()


    @classmethod
    def from_file(cls, path: str | Path):
        """
        Load a reference baseline from a JSON file.
        """

        path = Path(path)

        if not path.exists():
            raise DriftDetectionError(
                f"Reference baseline not found: {path}"
            )

        try:
            with path.open("r", encoding="utf-8") as file:
                baseline = json.load(file)

        except (json.JSONDecodeError, OSError) as exc:
            raise DriftDetectionError(
                f"Unable to load reference baseline: {exc}"
            ) from exc

        return cls(baseline)


    def _validate_baseline(self):
        """
        Validate feature definitions and baseline distributions.
        """

        for feature_name, feature in self.features.items():

            if not isinstance(feature, dict):
                raise DriftDetectionError(
                    f"Invalid baseline definition for '{feature_name}'."
                )

            feature_type = feature.get("type")

            if feature_type not in {"numerical", "categorical"}:
                raise DriftDetectionError(
                    f"Unsupported feature type for '{feature_name}': "
                    f"{feature_type}"
                )

            sample_count = feature.get("sample_count")
            missing_count = feature.get("missing_count")

            if (
                not isinstance(sample_count, int)
                or not isinstance(missing_count, int)
                or sample_count <= 0
                or missing_count < 0
                or missing_count > sample_count
            ):
                raise DriftDetectionError(
                    f"Invalid sample counts for '{feature_name}'."
                )

            if feature_type == "numerical":
                self._validate_numerical_baseline(
                    feature_name,
                    feature,
                )

            else:
                self._validate_categorical_baseline(
                    feature_name,
                    feature,
                )


    @staticmethod
    def _validate_proportions(
        proportions: list[float],
        feature_name: str,
    ):
        """
        Ensure proportions form a valid probability distribution.
        """

        values = np.asarray(proportions, dtype=float)

        if values.ndim != 1 or len(values) == 0:
            raise DriftDetectionError(
                f"Invalid proportions for '{feature_name}'."
            )

        if not np.all(np.isfinite(values)):
            raise DriftDetectionError(
                f"Non-finite proportions for '{feature_name}'."
            )

        if np.any(values < 0):
            raise DriftDetectionError(
                f"Negative proportions for '{feature_name}'."
            )

        if not np.isclose(values.sum(), 1.0):
            raise DriftDetectionError(
                f"Proportions for '{feature_name}' must sum to 1."
            )


    def _validate_numerical_baseline(
        self,
        feature_name: str,
        feature: dict,
    ):
        boundaries = feature.get("bin_boundaries")
        proportions = feature.get("bin_proportions")

        if not isinstance(boundaries, list):
            raise DriftDetectionError(
                f"Missing numerical boundaries for '{feature_name}'."
            )

        if len(boundaries) == 0:
            raise DriftDetectionError(
                f"No numerical boundaries for '{feature_name}'."
            )

        boundaries_array = np.asarray(boundaries, dtype=float)

        if not np.all(np.isfinite(boundaries_array)):
            raise DriftDetectionError(
                f"Invalid boundaries for '{feature_name}'."
            )

        if np.any(np.diff(boundaries_array) < 0):
            raise DriftDetectionError(
                f"Numerical boundaries must be sorted for "
                f"'{feature_name}'."
            )

        if len(np.unique(boundaries_array)) != len(boundaries_array):
            raise DriftDetectionError(
                f"Duplicate numerical boundaries for '{feature_name}'."
            )

        if not isinstance(proportions, list):
            raise DriftDetectionError(
                f"Missing numerical bucket proportions for "
                f"'{feature_name}'."
            )

        if len(proportions) != len(boundaries) + 1:
            raise DriftDetectionError(
                f"Incorrect bucket count for '{feature_name}'."
            )

        self._validate_proportions(
            proportions,
            feature_name,
        )


    def _validate_categorical_baseline(
        self,
        feature_name: str,
        feature: dict,
    ):
        proportions = feature.get("category_proportions")

        if not isinstance(proportions, dict) or not proportions:
            raise DriftDetectionError(
                f"Missing categorical proportions for '{feature_name}'."
            )

        if self.UNSEEN_CATEGORY in proportions:
            raise DriftDetectionError(
                f"Reserved category name used in '{feature_name}'."
            )

        self._validate_proportions(
            list(proportions.values()),
            feature_name,
        )


    @staticmethod
    def _add_missing_bucket(
        proportions: np.ndarray,
        missing_rate: float,
    ) -> list[float]:
        """
        Convert a non-missing distribution into a distribution
        that also accounts for missing observations.
        """

        valid_rate = 1.0 - missing_rate

        result = np.concatenate(
            [
                proportions * valid_rate,
                np.array([missing_rate]),
            ]
        )

        return result.tolist()


    def _reference_distribution(
        self,
        feature_name: str,
        feature: dict,
    ) -> tuple[list[float], list[str]]:
        """
        Build the reference distribution using the same bucket
        order as the current distribution.

        Numerical features:
            [numerical bins..., missing]

        Categorical features:
            [known categories..., unseen, missing]
        """

        sample_count = feature["sample_count"]
        missing_count = feature["missing_count"]

        missing_rate = missing_count / sample_count

        if feature["type"] == "numerical":

            proportions = np.asarray(
                feature["bin_proportions"],
                dtype=float,
            )

            labels = [
                f"bin_{index}"
                for index in range(len(proportions))
            ]

        else:

            categories = feature["category_proportions"]

            # Known reference categories.
            proportions = np.asarray(
                list(categories.values()),
                dtype=float,
            )

            labels = list(categories.keys())

            # The reference dataset contains no unseen categories
            # by definition. Include the bucket with zero proportion
            # so both distributions have the same structure.
            proportions = np.append(
                proportions,
                0.0,
            )

            labels.append(self.UNSEEN_CATEGORY)

        # Add the missing-value bucket for both feature types.
        labels.append("missing")

        distribution = self._add_missing_bucket(
            proportions,
            missing_rate,
        )

        return distribution, labels


    def _current_numerical_distribution(
        self,
        series: pd.Series,
        feature: dict,
    ) -> tuple[list[float], float]:

        numeric_series = pd.to_numeric(
            series,
            errors="raise",
        )

        missing_mask = numeric_series.isna()

        valid_values = numeric_series[~missing_mask].to_numpy(
            dtype=float
        )

        if not np.all(np.isfinite(valid_values)):
            raise DriftDetectionError(
                f"Non-finite numerical values found in "
                f"'{series.name}'."
            )

        missing_rate = float(missing_mask.mean())

        boundaries = np.asarray(
            feature["bin_boundaries"],
            dtype=float,
        )

        bucket_indices = np.searchsorted(
            boundaries,
            valid_values,
            side="left",
        )

        bucket_counts = np.bincount(
            bucket_indices,
            minlength=len(boundaries) + 1,
        )

        if len(valid_values) > 0:
            proportions = bucket_counts / len(valid_values)
        else:
            proportions = np.zeros(
                len(boundaries) + 1,
                dtype=float,
            )

        distribution = self._add_missing_bucket(
            proportions,
            missing_rate,
        )

        return distribution, missing_rate


    def _current_categorical_distribution(
        self,
        series: pd.Series,
        feature: dict,
    ) -> tuple[list[float], float, list[str]]:

        missing_mask = series.isna()

        valid_values = series[~missing_mask].astype(str)

        missing_rate = float(missing_mask.mean())

        reference_categories = list(
            feature["category_proportions"].keys()
        )

        # Include a separate bucket for previously unseen categories.
        categories = reference_categories + [
            self.UNSEEN_CATEGORY
        ]

        counts = valid_values.value_counts()

        bucket_counts = [
            int(counts.get(category, 0))
            for category in reference_categories
        ]

        unseen_count = sum(
            int(count)
            for category, count in counts.items()
            if category not in feature["category_proportions"]
        )

        bucket_counts.append(unseen_count)

        if len(valid_values) > 0:
            proportions = (
                np.asarray(bucket_counts, dtype=float)
                / len(valid_values)
            )
        else:
            proportions = np.zeros(
                len(categories),
                dtype=float,
            )

        distribution = self._add_missing_bucket(
            proportions,
            missing_rate,
        )

        categories.append("missing")

        return distribution, missing_rate, categories


    def detect(self, current_data: pd.DataFrame) -> dict[str, Any]:
        """
        Compare a production batch against the reference baseline.

        Returns a feature-level drift report.
        """

        if not isinstance(current_data, pd.DataFrame):
            raise DriftDetectionError(
                "Production data must be a pandas DataFrame."
            )

        if current_data.empty:
            raise DriftDetectionError(
                "Production data batch cannot be empty."
            )

        if current_data.columns.duplicated().any():
            raise DriftDetectionError(
                "Production data contains duplicate columns."
            )

        expected_features = set(self.features.keys())
        actual_features = set(current_data.columns)

        missing_features = sorted(
            expected_features - actual_features
        )

        unexpected_features = sorted(
            actual_features - expected_features
        )

        if missing_features or unexpected_features:
            raise DriftDetectionError(
                "Production feature schema mismatch. "
                f"Missing: {missing_features}. "
                f"Unexpected: {unexpected_features}."
            )

        # Ensure a deterministic feature order.
        current_data = current_data[
            list(self.features.keys())
        ]

        feature_results = {}

        for feature_name, feature in self.features.items():

            series = current_data[feature_name]

            reference_distribution, labels = (
                self._reference_distribution(
                    feature_name,
                    feature,
                )
            )

            if feature["type"] == "numerical":

                current_distribution, missing_rate = (
                    self._current_numerical_distribution(
                        series,
                        feature,
                    )
                )

            else:

                (
                    current_distribution,
                    missing_rate,
                    labels,
                ) = self._current_categorical_distribution(
                    series,
                    feature,
                )

            psi = calculate_psi(
                reference_distribution,
                current_distribution,
            )

            status = classify_drift(psi)

            reference_missing_rate = (
                feature["missing_count"]
                / feature["sample_count"]
            )

            feature_results[feature_name] = {
                "type": feature["type"],
                "psi": float(psi),
                "status": status,
                "reference_missing_rate": float(
                    reference_missing_rate
                ),
                "current_missing_rate": float(
                    missing_rate
                ),
                "reference_distribution": (
                    reference_distribution
                ),
                "current_distribution": (
                    current_distribution
                ),
                "bucket_labels": labels,
            }

        status_counts = {
            "stable": 0,
            "moderate": 0,
            "significant": 0,
        }

        for result in feature_results.values():
            status_counts[result["status"]] += 1

        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "reference_records": self.reference_records,
            "current_records": len(current_data),
            "feature_count": len(feature_results),
            "summary": status_counts,
            "features": feature_results,
        }
