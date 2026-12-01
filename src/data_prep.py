
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COL,
)
from .feature_engineering import add_engineered_features
from .validation import (
    validate_binary_target,
    validate_non_empty_dataframe,
    validate_no_missing_required_values,
    validate_training_dataframe,
)


RAW_FEATURE_COLUMNS = [
    "amount",
    "hour",
    "device_risk_score",
    "ip_risk_score",
    "transaction_type",
    "merchant_category",
    "country",
]

REQUIRED_RAW_COLUMNS = RAW_FEATURE_COLUMNS + [TARGET_COL]


def load_raw_data(path=None):
    """Load, validate and engineer the original transaction dataset."""
    csv_path = RAW_DATA_PATH if path is None else path

    df = pd.read_csv(csv_path)

    validate_non_empty_dataframe(
        df,
        context="raw fraud dataset",
    )

    missing = [
        column
        for column in REQUIRED_RAW_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Raw dataset is missing required columns: {missing}"
        )

    validate_no_missing_required_values(
        df,
        REQUIRED_RAW_COLUMNS,
        context="raw fraud dataset",
    )

    validate_binary_target(
        df,
        context="raw fraud dataset",
    )

    # Create engineered features.
    df = add_engineered_features(df)

    validate_training_dataframe(
        df,
        context="prepared fraud dataset",
    )

    return df


def train_validation_test_split(df):
    """Create stratified 70/15/15 train, validation and test splits."""
    validate_binary_target(
        df,
        context="fraud dataset",
    )

    development_df, test_df = train_test_split(
        df,
        test_size=0.15,
        stratify=df[TARGET_COL],
        random_state=RANDOM_STATE,
    )

    train_df, validation_df = train_test_split(
        development_df,
        test_size=0.15 / 0.85,
        stratify=development_df[TARGET_COL],
        random_state=RANDOM_STATE,
    )

    return train_df, validation_df, test_df


def train_test_split_stratified(df):
    """Create stratified 80/20 training and testing splits."""
    validate_binary_target(
        df,
        context="fraud dataset",
    )

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df[TARGET_COL],
        random_state=RANDOM_STATE,
    )

    return train_df, test_df


def save_processed(train_df, validation_df, test_df):
    """Save processed datasets to the processed data directory."""
    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_df.to_csv(
        PROCESSED_DATA_DIR / "transactions_train.csv",
        index=False,
    )

    validation_df.to_csv(
        PROCESSED_DATA_DIR / "transactions_validation.csv",
        index=False,
    )

    test_df.to_csv(
        PROCESSED_DATA_DIR / "transactions_test.csv",
        index=False,
    )


def main():
    """Prepare and save all three processed datasets."""
    df = load_raw_data()

    train_df, validation_df, test_df = (
        train_validation_test_split(df)
    )

    # Validate each split.
    for name, split_df in [
        ("training", train_df),
        ("validation", validation_df),
        ("testing", test_df),
    ]:
        validate_training_dataframe(
            split_df,
            context=f"{name} dataset",
        )

    print("Dataset splitting completed.")
    print(f"Training samples: {len(train_df):,}")
    print(f"Validation samples: {len(validation_df):,}")
    print(f"Test samples: {len(test_df):,}")

    print("\nEngineered features:")
    print([
        "log_amount",
        "combined_risk_score",
        "time_period",
    ])

    print("\nFraud rates:")
    print(f"Train:      {train_df[TARGET_COL].mean():.2%}")
    print(f"Validation: {validation_df[TARGET_COL].mean():.2%}")
    print(f"Test:       {test_df[TARGET_COL].mean():.2%}")

    save_processed(
        train_df,
        validation_df,
        test_df,
    )

    print("\nProcessed datasets saved successfully.")


if __name__ == "__main__":
    main()
