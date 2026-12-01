
from __future__ import annotations

import numpy as np
import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create reusable transaction-risk features for SentinelGuard.

    Original columns are preserved.
    Returns a new DataFrame without modifying the input.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    result = df.copy()

    required_columns = [
        "amount",
        "hour",
        "device_risk_score",
        "ip_risk_score",
    ]

    missing = [
        column
        for column in required_columns
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Cannot engineer features. Missing columns: {missing}"
        )

    # Convert source columns to numeric values.
    for column in required_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        )

    # Validate transaction amount.
    if (result["amount"] < 0).any():
        raise ValueError("Transaction amount cannot be negative.")

    # Validate transaction hour.
    if not result["hour"].between(0, 23).all():
        raise ValueError(
            "Transaction hour must be between 0 and 23."
        )

    # Validate device and IP risk scores.
    for column in [
        "device_risk_score",
        "ip_risk_score",
    ]:
        if not result[column].between(0, 1).all():
            raise ValueError(
                f"{column} must contain values between 0 and 1."
            )

    # Feature 1: Logarithmic transaction amount.
    result["log_amount"] = np.log1p(result["amount"])

    # Feature 2: Combined device and IP risk.
    result["combined_risk_score"] = (
        result["device_risk_score"]
        + result["ip_risk_score"]
    ) / 2

    # Feature 3: Difference between device and IP risk.
    result["risk_score_difference"] = (
        result["device_risk_score"]
        - result["ip_risk_score"]
    ).abs()

    # Feature 4: Interaction between amount and risk.
    result["amount_risk_interaction"] = (
        result["log_amount"]
        * result["combined_risk_score"]
    )

    # Feature 5: Transaction time category.
    conditions = [
        result["hour"].between(5, 11),
        result["hour"].between(12, 16),
        result["hour"].between(17, 20),
    ]

    categories = [
        "morning",
        "afternoon",
        "evening",
    ]

    result["time_period"] = np.select(
        conditions,
        categories,
        default="night",
    )

    # Feature 6: Night-time indicator.
    result["is_night"] = (
        (result["hour"] >= 21)
        | (result["hour"] < 5)
    ).astype(int)

    # Check derived numerical features.
    derived_columns = [
        "log_amount",
        "combined_risk_score",
        "risk_score_difference",
        "amount_risk_interaction",
    ]

    if not np.isfinite(
        result[derived_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Feature engineering produced non-finite values."
        )

    return result
