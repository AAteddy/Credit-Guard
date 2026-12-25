import pandas as pd
import pytest


@pytest.fixture
def valid_customer_data() -> pd.DataFrame:
    """Return one synthetic customer record for inference tests."""

    return pd.DataFrame(
        [
            {
                "limit_bal": 200000,
                "sex": 1,
                "education": 2,
                "marriage": 1,
                "age": 35,
                "pay_0": 0,
                "pay_2": 0,
                "pay_3": 0,
                "pay_4": 0,
                "pay_5": 0,
                "pay_6": 0,
                "bill_amt1": 45000,
                "bill_amt2": 42000,
                "bill_amt3": 40000,
                "bill_amt4": 38000,
                "bill_amt5": 35000,
                "bill_amt6": 32000,
                "pay_amt1": 5000,
                "pay_amt2": 4500,
                "pay_amt3": 4000,
                "pay_amt4": 3500,
                "pay_amt5": 3000,
                "pay_amt6": 2500,
            }
        ]
    )


@pytest.fixture
def valid_customer_batch(
    valid_customer_data: pd.DataFrame,
) -> pd.DataFrame:
    """Return three synthetic records with distinct input values."""

    batch = pd.concat(
        [valid_customer_data.copy() for _ in range(3)],
        ignore_index=True,
    )

    batch.loc[1, ["pay_0", "pay_2", "pay_3"]] = [2, 2, 1]
    batch.loc[2, ["pay_0", "pay_2"]] = [1, 0]
    batch.loc[2, "limit_bal"] = 100000

    # Use nonconsecutive indexes to test index preservation.
    batch.index = pd.Index([101, 205, 309])

    return batch