
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .config import (
    TARGET_COL,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    RANDOM_STATE,
)
from .features import build_preprocessor
from .validation import validate_training_dataframe


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_train.csv"
VALIDATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_validation.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    validate_training_dataframe(train_df)
    validate_training_dataframe(validation_df)

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X_train = train_df[feature_columns].copy()
    y_train = train_df[TARGET_COL].astype(int)

    X_validation = validation_df[feature_columns].copy()
    y_validation = validation_df[TARGET_COL].astype(int)

    return X_train, y_train, X_validation, y_validation


def build_pipeline(scale_pos_weight: float) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "clf",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    tree_method="hist",
                    scale_pos_weight=scale_pos_weight,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )


def calculate_metrics(y_true, probabilities, threshold=0.50):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": threshold,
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
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def main():
    print("Loading datasets...")

    X_train, y_train, X_validation, y_validation = load_data()

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_validation)}")

    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())

    scale_pos_weight = negative_count / max(positive_count, 1)

    print(f"Training fraud samples: {positive_count}")
    print(f"Training legitimate samples: {negative_count}")
    print(f"Scale positive weight: {scale_pos_weight:.4f}")

    pipeline = build_pipeline(scale_pos_weight)

    parameter_grid = {
        "clf__n_estimators": [150, 250, 350],
        "clf__max_depth": [3, 4, 5],
        "clf__learning_rate": [0.03, 0.05, 0.08],
        "clf__subsample": [0.7, 0.8, 0.9],
        "clf__colsample_bytree": [0.7, 0.8, 0.9],
        "clf__min_child_weight": [1, 3, 5],
        "clf__reg_lambda": [1, 2, 5],
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_grid,
        n_iter=20,
        scoring="average_precision",
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        refit=True,
    )

    print("\nStarting XGBoost hyperparameter tuning...")

    start_time = time.perf_counter()

    search.fit(X_train, y_train)

    tuning_time = time.perf_counter() - start_time

    print("\nTuning completed.")

    print("\nBest cross-validation Average Precision:")
    print(search.best_score_)

    print("\nBest hyperparameters:")
    print(json.dumps(search.best_params_, indent=2))

    best_model = search.best_estimator_

    validation_probabilities = best_model.predict_proba(
        X_validation
    )[:, 1]

    validation_metrics = calculate_metrics(
        y_validation,
        validation_probabilities,
        threshold=0.50,
    )

    print("\nValidation metrics at threshold 0.50:")
    print(json.dumps(validation_metrics, indent=2))

    results = {
        "model": "Tuned XGBoost",
        "tuning_method": "RandomizedSearchCV",
        "cv_folds": 3,
        "iterations": 20,
        "scoring": "average_precision",
        "best_cv_average_precision": float(search.best_score_),
        "best_parameters": search.best_params_,
        "tuning_time_seconds": round(tuning_time, 4),
        "validation_metrics_at_0.50": validation_metrics,
        "warning": (
            "Validation results are for model selection. "
            "Final performance must be measured on untouched test data."
        ),
    }

    output_path = OUTPUT_DIR / "xgboost_tuning_results.json"

    output_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\nSaved tuning report:")
    print(output_path)


if __name__ == "__main__":
    main()
