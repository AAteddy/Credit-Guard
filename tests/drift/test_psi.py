import pytest

from credit_risk.drift.psi import (
    calculate_psi,
    classify_drift,
)


def test_identical_distributions():
    reference = [0.2, 0.3, 0.5]

    result = calculate_psi(
        reference,
        reference,
    )

    assert result == pytest.approx(0.0)


def test_moderate_drift():
    result = calculate_psi(
        [0.5, 0.5],
        [0.7, 0.3],
    )

    assert classify_drift(result) == "moderate"


def test_significant_drift():
    result = calculate_psi(
        [0.5, 0.5],
        [0.9, 0.1],
    )

    assert classify_drift(result) == "significant"


def test_zero_frequency_handling():
    result = calculate_psi(
        [0.8, 0.2, 0.0],
        [0.6, 0.3, 0.1],
    )

    assert result > 0


def test_empty_distributions():
    with pytest.raises(ValueError):
        calculate_psi([], [])


def test_different_bucket_counts():
    with pytest.raises(ValueError):
        calculate_psi(
            [0.5, 0.5],
            [0.3, 0.3, 0.4],
        )


def test_invalid_proportions():
    with pytest.raises(ValueError):
        calculate_psi(
            [0.5, 0.5],
            [0.4, 0.4],
        )


@pytest.mark.parametrize(
    "score,expected",
    [
        (0.0, "stable"),
        (0.09, "stable"),
        (0.10, "moderate"),
        (0.24, "moderate"),
        (0.25, "significant"),
        (0.50, "significant"),
    ],
)
def test_classify_drift(score, expected):
    assert classify_drift(score) == expected