
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
)
from .feature_engineering import add_engineered_features


PREDICTION_COLUMNS = ["fraud_probability", "fraud_flag"]

RAW_NUMERIC_FEATURES = [
    "amount",
    "hour",
    "device_risk_score",
    "ip_risk_score",
]

RAW_CATEGORICAL_FEATURES = [
    "transaction_type",
    "merchant_category",
    "country",
]

RAW_FEATURE_COLUMNS = (
    RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES
)

REQUIRED_FEATURE_COLUMNS = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

REQUIRED_TRAINING_COLUMNS = (
    RAW_FEATURE_COLUMNS + [TARGET_COL]
)


class DataValidationError(ValueError):
    """Raised when transaction data does not satisfy the expected schema."""


def _as_list(values: Iterable[str]) -> list[str]:
    return [str(value) for value in values]


def validate_non_empty_dataframe(
    df: pd.DataFrame,
    *,
    context: str = "dataframe",
) -> None:
    """Validate universal dataframe requirements."""
    if df is None:
        raise DataValidationError(f"{context} is None.")

    if not isinstance(df, pd.DataFrame):
        raise DataValidationError(
            f"{context} must be a pandas DataFrame."
        )

    if df.empty:
        raise DataValidationError(f"{context} is empty.")

    if len(df.columns) == 0:
        raise DataValidationError(f"{context} has no columns.")

    if df.columns.duplicated().any():
        duplicates = sorted({
            str(col)
            for col in df.columns[df.columns.duplicated(keep=False)]
        })
        raise DataValidationError(
            f"{context} contains duplicate columns: {duplicates}"
        )


def validate_required_columns(
    df: pd.DataFrame,
    required_columns: Sequence[str],
    *,
    context: str = "dataframe",
) -> None:
    """Check that all required columns exist."""
    validate_non_empty_dataframe(df, context=context)

    required = _as_list(required_columns)
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise DataValidationError(
            f"{context} is missing required columns: {missing}"
        )


def validate_no_missing_required_values(
    df: pd.DataFrame,
    required_columns: Sequence[str],
    *,
    context: str = "dataframe",
) -> None:
    """Check required columns for missing or blank values."""
    cols = [col for col in required_columns if col in df.columns]

    missing_counts = df[cols].isna().sum()

    bad = {
        str(col): int(count)
        for col, count in missing_counts.items()
        if int(count) > 0
    }

    for col in cols:
        if (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
        ):
            blank_count = int(
                df[col].astype("string").str.strip().eq("").sum()
            )
            if blank_count:
                bad[str(col)] = bad.get(str(col), 0) + blank_count

    if bad:
        raise DataValidationError(
            f"{context} has missing or blank values: {bad}"
        )


def validate_numeric_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    *,
    context: str = "dataframe",
) -> None:
    """Check that numeric columns contain finite numeric values."""
    errors = {}

    for col in columns:
        if col not in df.columns:
            continue

        numeric = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if numeric.isna().any():
            errors[col] = "contains non-numeric or missing values"
            continue

        if not np.isfinite(
            numeric.to_numpy(dtype=float)
        ).all():
            errors[col] = "contains non-finite values"

    if errors:
        raise DataValidationError(
            f"{context} has invalid numeric columns: {errors}"
        )


def validate_numeric_features(
    df: pd.DataFrame,
    *,
    context: str = "dataframe",
) -> None:
    """Validate the numeric features used by the model."""
    validate_numeric_columns(
        df,
        NUMERIC_FEATURES,
        context=context,
    )


def validate_binary_target(
    df: pd.DataFrame,
    *,
    context: str = "dataframe",
) -> None:
    """Check that the target contains only binary 0/1 labels."""
    validate_required_columns(
        df,
        [TARGET_COL],
        context=context,
    )

    target = pd.to_numeric(
        df[TARGET_COL],
        errors="coerce",
    )

    if target.isna().any():
        raise DataValidationError(
            f"{context} target contains missing or invalid values."
        )

    if not target.isin([0, 1]).all():
        raise DataValidationError(
            f"{context} target must contain only binary labels 0 and 1."
        )


def validate_training_dataframe(
    df: pd.DataFrame,
    *,
    context: str = "training data",
) -> None:
    """
    Validate raw training data and check its engineered features.

    Feature engineering is performed on a copy, so the original
    dataframe is not modified.
    """
    validate_required_columns(
        df,
        REQUIRED_TRAINING_COLUMNS,
        context=context,
    )

    validate_no_missing_required_values(
        df,
        REQUIRED_TRAINING_COLUMNS,
        context=context,
    )

    validate_numeric_columns(
        df,
        RAW_NUMERIC_FEATURES,
        context=context,
    )

    validate_binary_target(
        df,
        context=context,
    )

    try:
        engineered_df = add_engineered_features(df)
    except (ValueError, TypeError) as exc:
        raise DataValidationError(
            f"{context} feature engineering failed: {exc}"
        ) from exc

    validate_required_columns(
        engineered_df,
        REQUIRED_FEATURE_COLUMNS,
        context=context,
    )

    validate_no_missing_required_values(
        engineered_df,
        REQUIRED_FEATURE_COLUMNS,
        context=context,
    )

    validate_numeric_features(
        engineered_df,
        context=context,
    )


def validate_scoring_dataframe(
    df: pd.DataFrame,
    *,
    context: str = "scoring data",
) -> None:
    """Validate raw transaction data before feature engineering."""
    validate_required_columns(
        df,
        RAW_FEATURE_COLUMNS,
        context=context,
    )

    validate_no_missing_required_values(
        df,
        RAW_FEATURE_COLUMNS,
        context=context,
    )

    validate_numeric_columns(
        df,
        RAW_NUMERIC_FEATURES,
        context=context,
    )


def prepare_features_for_scoring(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Validate raw transactions, create engineered features,
    and return exactly the model input columns.
    """
    validate_scoring_dataframe(
        df,
        context="scoring data",
    )

    try:
        engineered_df = add_engineered_features(df)
    except (ValueError, TypeError) as exc:
        raise DataValidationError(
            f"Feature engineering failed: {exc}"
        ) from exc

    validate_required_columns(
        engineered_df,
        REQUIRED_FEATURE_COLUMNS,
        context="engineered scoring data",
    )

    validate_no_missing_required_values(
        engineered_df,
        REQUIRED_FEATURE_COLUMNS,
        context="engineered scoring data",
    )

    validate_numeric_features(
        engineered_df,
        context="engineered scoring data",
    )

    return engineered_df[REQUIRED_FEATURE_COLUMNS].copy()


def validate_threshold(threshold: float) -> float:
    """Validate and normalize a decision threshold."""
    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"Threshold must be numeric. Received: {threshold}"
        ) from exc

    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise DataValidationError(
            f"Threshold must be between 0 and 1. Received: {threshold}"
        )

    return threshold
