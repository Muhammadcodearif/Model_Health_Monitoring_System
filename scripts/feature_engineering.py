
import numpy as np


def create_features(df):

    df = df.copy()

    # Categorical cleaning

    df["education"] = df["education"].replace({
        0: 4,
        5: 4,
        6: 4
    })

    df["marriage"] = df["marriage"].replace({
        0: 3
    })

    # Repayment status columns

    pay_status = [
        "pay_0",
        "pay_2",
        "pay_3",
        "pay_4",
        "pay_5",
        "pay_6"
    ]

    bill_columns = [
        f"bill_amt{i}"
        for i in range(1, 7)
    ]

    payment_columns = [
        f"pay_amt{i}"
        for i in range(1, 7)
    ]

    # 1. Number of delayed payments

    df["delay_count"] = (
        df[pay_status] > 0
    ).sum(axis=1)

    # 2. Maximum repayment delay

    df["max_delay"] = (
        df[pay_status].max(axis=1)
    )

    # 3. Average repayment status

    df["mean_delay"] = (
        df[pay_status].mean(axis=1)
    )

    # 4. Average bill amount

    df["mean_bill"] = (
        df[bill_columns].mean(axis=1)
    )

    # 5. Average payment amount

    df["mean_payment"] = (
        df[payment_columns].mean(axis=1)
    )

    # 6. Average credit utilization

    df["utilization"] = (
        df["mean_bill"] /
        df["limit_bal"].clip(lower=1)
    )

    # 7. Payment to bill ratio

    df["payment_ratio"] = (
        df[payment_columns].sum(axis=1) /
        df[bill_columns]
        .clip(lower=0)
        .sum(axis=1)
        .clip(lower=1)
    )

    # 8. Recent credit utilization

    df["recent_utilization"] = (
        df["bill_amt1"] /
        df["limit_bal"].clip(lower=1)
    )

    # 9. Change in bill amount

    df["bill_change"] = (
        df["bill_amt1"] -
        df["bill_amt6"]
    )

    # Handle infinite values

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df
