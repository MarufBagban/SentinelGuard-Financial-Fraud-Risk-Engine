
from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    roc_auc_score,
)

from .config import (
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    TARGET_COL,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)
from .features import build_pipeline
from .validation import validate_training_dataframe


def load_processed_data():
    """Load and validate train and validation datasets."""

    train_path = PROCESSED_DATA_DIR / "transactions_train.csv"
    validation_path = (
        PROCESSED_DATA_DIR / "transactions_validation.csv"
    )

    if not train_path.exists() or not validation_path.exists():
        raise FileNotFoundError(
            f"Processed train/validation files not found in "
            f"{PROCESSED_DATA_DIR}. Run data_prep.py first."
        )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    validate_training_dataframe(
        train_df,
        context="processed training data",
    )
    validate_training_dataframe(
        validation_df,
        context="processed validation data",
    )

    return train_df, validation_df



def train_and_evaluate() -> dict:
    """Train on training data and evaluate on validation data."""

    train_df, validation_df = load_processed_data()

    feature_columns = (
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )

    X_train = train_df[feature_columns].copy()
    y_train = train_df[TARGET_COL].astype(int)

    X_validation = validation_df[feature_columns].copy()
    y_validation = validation_df[TARGET_COL].astype(int)

    # Train only on the training dataset.
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Evaluate on validation data.
    y_proba = pipeline.predict_proba(X_validation)[:, 1]
    y_pred_default = (y_proba >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_validation, y_proba)
    average_precision = average_precision_score(
        y_validation,
        y_proba,
    )
    brier_score = brier_score_loss(
        y_validation,
        y_proba,
    )

    cls_report = classification_report(
        y_validation,
        y_pred_default,
        output_dict=True,
        digits=3,
        zero_division=0,
    )

    metrics = {
        "roc_auc": float(roc_auc),
        "average_precision": float(average_precision),
        "brier_score": float(brier_score),
        "classification_report_default_threshold": cls_report,
        "n_train_samples": int(len(y_train)),
        "n_validation_samples": int(len(y_validation)),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_validation": float(y_validation.mean()),
        "evaluation_dataset": "validation",
        "feature_columns": feature_columns,
        "note": (
            "This synthetic demo dataset has overlapping classes "
            "and injected label noise. Validation metrics are "
            "workflow checks, not real-world fraud benchmark results. "
            "The final test dataset is kept separate for final evaluation."
        ),
    }

    model_path = MODELS_DIR / "fraud_pipeline.joblib"
    joblib.dump(pipeline, model_path)

    metrics_path = METRICS_DIR / "metrics.json"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")

    print("\n=== Validation metrics ===")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Average precision: {average_precision:.4f}")
    print(f"Brier score: {brier_score:.4f}")

    return metrics



def main() -> None:
    metrics = train_and_evaluate()

    print("\n=== Metrics summary ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
