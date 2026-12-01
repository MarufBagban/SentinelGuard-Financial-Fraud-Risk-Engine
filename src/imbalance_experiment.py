
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    RANDOM_STATE,
)
from .features import build_preprocessor, build_model
from .validation import validate_training_dataframe


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_train.csv"
)
VALIDATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_validation.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.50



def load_data():
    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    validate_training_dataframe(
        train_df,
        context="training data",
    )
    validate_training_dataframe(
        validation_df,
        context="validation data",
    )

    feature_columns = (
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )

    X_train = train_df[feature_columns].copy()
    y_train = train_df[TARGET_COL].astype(int)

    X_validation = validation_df[feature_columns].copy()
    y_validation = validation_df[TARGET_COL].astype(int)

    # Preserve categorical columns as strings.
    for column in CATEGORICAL_FEATURES:
        X_train[column] = X_train[column].astype(str)
        X_validation[column] = X_validation[column].astype(str)

    return X_train, y_train, X_validation, y_validation



def build_logistic_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_random_forest_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("clf", build_model()),
        ]
    )


def build_smote_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            (
                "numeric",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
        ],
        remainder="drop",
    )


def calculate_metrics(
    y_true,
    probabilities,
    threshold: float = THRESHOLD,
) -> dict:
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "false_positive_rate": float(
            fp / (fp + tn) if (fp + tn) else 0.0
        ),
        "specificity": float(
            tn / (tn + fp) if (tn + fp) else 0.0
        ),
        "flagged_rate": float(predictions.mean()),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def apply_smote_to_training_data(X_train, y_train):
    """
    Resample training data only.

    SMOTENC handles categorical columns as categorical values.
    """
    categorical_indices = [
        X_train.columns.get_loc(column)
        for column in CATEGORICAL_FEATURES
    ]

    sampler = SMOTENC(
        categorical_features=categorical_indices,
        sampling_strategy="auto",
        random_state=RANDOM_STATE,
        k_neighbors=3,
    )

    X_resampled, y_resampled = sampler.fit_resample(
        X_train,
        y_train,
    )

    X_resampled = pd.DataFrame(
        X_resampled,
        columns=X_train.columns,
    )

    for column in CATEGORICAL_FEATURES:
        X_resampled[column] = X_resampled[column].astype(
            X_train[column].dtype
        )

    y_resampled = pd.Series(
        y_resampled,
        name=TARGET_COL,
        dtype=int,
    )

    return X_resampled, y_resampled


def evaluate_model(
    name,
    pipeline,
    X_train,
    y_train,
    X_validation,
    y_validation,
):
    start_time = time.perf_counter()

    pipeline.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    probabilities = pipeline.predict_proba(X_validation)[:, 1]

    metrics = calculate_metrics(
        y_validation,
        probabilities,
    )

    return {
        "experiment": name,
        "training_time_seconds": round(training_time, 4),
        "training_samples": len(X_train),
        "training_fraud_rate": float(y_train.mean()),
        "validation_samples": len(X_validation),
        "validation_fraud_rate": float(y_validation.mean()),
        "threshold": THRESHOLD,
        **metrics,
    }


def main():
    print("Loading training and validation datasets...")

    X_train, y_train, X_validation, y_validation = load_data()

    print(f"Original training samples: {len(X_train)}")
    print(f"Original training fraud rate: {y_train.mean():.2%}")
    print(f"Validation samples: {len(X_validation)}")
    print(f"Validation fraud rate: {y_validation.mean():.2%}")

    print("\nApplying SMOTENC to training data only...")

    X_smote, y_smote = apply_smote_to_training_data(
        X_train,
        y_train,
    )

    print(f"Resampled training samples: {len(X_smote)}")
    print(f"Resampled fraud rate: {y_smote.mean():.2%}")

    experiments = [
        (
            "Logistic Regression - Class Weight",
            build_logistic_pipeline(),
            X_train,
            y_train,
        ),
        (
            "Logistic Regression - SMOTENC",
            Pipeline(
                steps=[
                    ("preprocess", build_preprocessor()),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight=None,
                            max_iter=2000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            X_smote,
            y_smote,
        ),
        (
            "Random Forest - Class Weight",
            build_random_forest_pipeline(),
            X_train,
            y_train,
        ),
        (
            "Random Forest - SMOTENC",
            Pipeline(
                steps=[
                    ("preprocess", build_preprocessor()),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=8,
                            class_weight=None,
                            n_jobs=-1,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            X_smote,
            y_smote,
        ),
    ]

    results = []

    for name, pipeline, X_fit, y_fit in experiments:
        print(f"\nTraining: {name}")

        result = evaluate_model(
            name,
            pipeline,
            X_fit,
            y_fit,
            X_validation,
            y_validation,
        )

        results.append(result)

        print(json.dumps(result, indent=2))

    results_df = pd.DataFrame(results)

    csv_path = OUTPUT_DIR / "imbalance_experiment.csv"
    json_path = OUTPUT_DIR / "imbalance_experiment.json"

    results_df.to_csv(csv_path, index=False)

    json_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n=== IMBALANCE EXPERIMENT RESULTS ===")
    print(results_df.to_string(index=False))

    print("\nSaved reports:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
