import numpy as np
import pandas as pd

# original feature groups
PROFILE_FEATURES = [
    "limit_bal",
    "sex",
    "education",
    "marriage",
    "age",
]

REPAYMENT_FEATURES = [
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
]

BILL_FEATURES = [
    "bill_amt1",
    "bill_amt2",
    "bill_amt3",
    "bill_amt4",
    "bill_amt5",
    "bill_amt6",
]

PAYMENT_FEATURES = [
    "pay_amt1",
    "pay_amt2",
    "pay_amt3",
    "pay_amt4",
    "pay_amt5",
    "pay_amt6",
]

# engineered features
SEVERITY_FEATURES = [
    "max_delay_severity",
    "avg_delay_severity",
    "total_delay_severity",
    "num_severe_delays",
]

PERSISTENCE_FEATURES = [
    "longest_delayed_streak",
    "recent_delayed",
    "recent_delayed_streak",
]

UTILIZATION_FEATURES = [
    "avg_utilization",
    "max_utilization",
    "min_utilization",
    "std_utilization",
]

PAYMENT_BEHAVIOR_FEATURES = [
    "log_payment_coverage_ratio",
    "num_payment_months",
    "num_fully_paid_months",
    "num_overpaid_months",
    "has_positive_bill_history",
]

# feature groups
CANDIDATE_FEATURES = (
    PROFILE_FEATURES
    + REPAYMENT_FEATURES
    + BILL_FEATURES
    + PAYMENT_FEATURES
    + ["num_delayed_months"]
)

# Candidate B feature
CANDIDATE_B_FEATURES = list(
    dict.fromkeys(
        CANDIDATE_FEATURES
        + PAYMENT_BEHAVIOR_FEATURES
        + SEVERITY_FEATURES
        + PERSISTENCE_FEATURES
        + UTILIZATION_FEATURES
    )
)


# feature-engineering function
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    pay_columns = REPAYMENT_FEATURES
    
    bill_columns = BILL_FEATURES
    
    payment_columns = PAYMENT_FEATURES
    
    # --------------------------------------------------
    # Delinquency count
    # --------------------------------------------------
    
    df["num_delayed_months"] = (
        df[pay_columns] > 0
    ).sum(axis=1)
    
    # --------------------------------------------------
    # Delinquency severity
    # --------------------------------------------------
    
    df["max_delay_severity"] = (
        df[pay_columns].max(axis=1)
    )

    df["avg_delay_severity"] = (
        df[pay_columns].mean(axis=1)
    )

    df["total_delay_severity"] = (
        df[pay_columns]
        .clip(lower=0)
        .sum(axis=1)
    )

    df["num_severe_delays"] = (
        df[pay_columns] >= 2
    ).sum(axis=1)
    
    # --------------------------------------------------
    # Delinquency persistence
    # --------------------------------------------------
    
    df["longest_delayed_streak"] = (
        df[pay_columns]
        .apply(longest_consecutive_delays, axis=1)
    )

    df["recent_delayed"] = (
        df["pay_0"] > 0
    ).astype(int)

    df["recent_delayed_streak"] = (
        df[pay_columns]
        .apply(recent_delayed_streak, axis=1)
    )
    
    # --------------------------------------------------
    # Credit utilization
    # --------------------------------------------------
    
    positive_bill = (
        df[bill_columns]
        .clip(lower=0)
    )

    utilization_matrix = (
        positive_bill
        .div(df["limit_bal"], axis=0)
    )

    df["avg_utilization"] = (
        utilization_matrix.mean(axis=1)
    )

    df["max_utilization"] = (
        utilization_matrix.max(axis=1)
    )

    df["min_utilization"] = (
        utilization_matrix.min(axis=1)
    )

    df["std_utilization"] = (
        utilization_matrix.std(axis=1)
    )
    
    # --------------------------------------------------
    # Payment behavior
    # --------------------------------------------------
    
    total_positive_bill = (
        positive_bill.sum(axis=1)
    )

    total_payment = (
        df[payment_columns].sum(axis=1)
    )

    df["payment_coverage_ratio"] = np.where(
        total_positive_bill > 0,
        total_payment / total_positive_bill,
        np.nan,
    )

    df["num_payment_months"] = (
        df[payment_columns] > 0
    ).sum(axis=1)

    fully_paid_matrix = (
        df[payment_columns].to_numpy()
        >= positive_bill.to_numpy()
    )

    positive_bill_matrix = (
        positive_bill.to_numpy() > 0
    )

    df["num_fully_paid_months"] = (
        fully_paid_matrix
        & positive_bill_matrix
    ).sum(axis=1)

    overpaid_matrix = (
        df[payment_columns].to_numpy()
        > positive_bill.to_numpy()
    )

    df["num_overpaid_months"] = (
        overpaid_matrix
        & positive_bill_matrix
    ).sum(axis=1)

    df["has_positive_bill_history"] = (
        total_positive_bill > 0
    ).astype(int)

    df["log_payment_coverage_ratio"] = (
        np.log1p(
            df["payment_coverage_ratio"]
        ).fillna(0)
    )
    
    return df


def longest_consecutive_delays(row):
    max_streak = 0
    current_streak = 0

    for value in row:
        if value > 0:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0

    return max_streak


def recent_delayed_streak(row):
    streak = 0

    for value in row.values:
        if value > 0:
            streak += 1
        else:
            break

    return streak