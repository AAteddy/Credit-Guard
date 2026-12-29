import math

from collections.abc import Sequence


STABLE_THRESHOLD = 0.10
SIGNIFICANT_THRESHOLD = 0.25

EPSILON = 0.000001


def calculate_psi(
    reference_proportions: Sequence[float],
    current_proportions: Sequence[float],
    epsilon: float = EPSILON,
) -> float:
    """
    Calculate Population Stability Index (PSI).

    Both distributions must use identical buckets.
    """

    if not reference_proportions:
        raise ValueError(
            "Reference proportions cannot be empty."
        )

    if len(reference_proportions) != len(
        current_proportions
    ):
        raise ValueError(
            "Distributions must have the same number of buckets."
        )

    if not 0 < epsilon < 1:
        raise ValueError(
            "Epsilon must be between 0 and 1."
        )

    for distribution in (
        reference_proportions,
        current_proportions,
    ):
        if any(
            not math.isfinite(value) or value < 0
            for value in distribution
        ):
            raise ValueError(
                "Proportions must be finite and non-negative."
            )

        if not math.isclose(
            sum(distribution),
            1.0,
            abs_tol=1e-6,
        ):
            raise ValueError(
                "Proportions must sum to 1."
            )

    # Smooth zero-frequency buckets and normalize
    # each distribution before calculating PSI.
    reference = [
        max(value, epsilon)
        for value in reference_proportions
    ]

    current = [
        max(value, epsilon)
        for value in current_proportions
    ]

    reference_total = sum(reference)
    current_total = sum(current)

    reference = [
        value / reference_total
        for value in reference
    ]

    current = [
        value / current_total
        for value in current
    ]

    psi = sum(
        (actual - expected)
        * math.log(actual / expected)
        for expected, actual in zip(reference, current)
    )

    return max(float(psi), 0.0)


def classify_drift(psi: float) -> str:
    """
    Classify a PSI score using initial
    credit-risk monitoring thresholds.
    """

    if not math.isfinite(psi) or psi < 0:
        raise ValueError(
            "PSI must be finite and non-negative."
        )

    if psi < STABLE_THRESHOLD:
        return "stable"

    if psi < SIGNIFICANT_THRESHOLD:
        return "moderate"

    return "significant"