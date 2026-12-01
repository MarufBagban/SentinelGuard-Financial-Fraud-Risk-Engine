
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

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

from .config import (
    TARGET_COL,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)
from .features import build_preprocessor, build_model
from .validation import validate_training_dataframe


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_train.csv"
VALIDATION_PATH = (
    PROJECT_ROOT / "data" / "processed" / "transactions_validation.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [
    0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
    0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
    0.70, 0.75, 0.80, 0.85, 0.90,
]

TARGET_RECALL = 0.80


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


def build_logistic_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )


def build_xgboost_pipeline(scale_pos_weight: float) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "clf",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    n_estimators=300,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    scale_pos_weight=scale_pos_weight,
                    tree_method="hist",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def calculate_threshold_metrics(
    y_true: pd.Series,
    probabilities,
    threshold: float,
) -> dict:
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": threshold,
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


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
):
    start_time = time.perf_counter()

    pipeline.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    probabilities = pipeline.predict_proba(X_validation)[:, 1]

    baseline_metrics = calculate_threshold_metrics(
        y_validation,
        probabilities,
        0.50,
    )

    model_summary = {
        "model": name,
        "roc_auc": float(
            roc_auc_score(y_validation, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y_validation, probabilities)
        ),
        **{
            key: value
            for key, value in baseline_metrics.items()
            if key != "threshold"
        },
        "training_time_seconds": round(training_time, 4),
    }

    threshold_results = []

    for threshold in THRESHOLDS:
        metrics = calculate_threshold_metrics(
            y_validation,
            probabilities,
            threshold,
        )

        metrics["model"] = name
        threshold_results.append(metrics)

    return model_summary, threshold_results


def summarize_best_thresholds(
    threshold_results: list[dict],
) -> dict:
    best_f1 = max(
        threshold_results,
        key=lambda row: row["f1"],
    )

    high_recall_candidates = [
        row for row in threshold_results
        if row["recall"] > TARGET_RECALL
    ]

    best_high_recall = None

    if high_recall_candidates:
        best_high_recall = min(
            high_recall_candidates,
            key=lambda row: (
                row["false_positive_rate"],
                -row["precision"],
            ),
        )

    return {
        "best_f1_threshold": best_f1,
        "high_recall_policy": (
            {
                "status": "available",
                "target_recall": f"> {TARGET_RECALL:.0%}",
                "metrics": best_high_recall,
            }
            if best_high_recall
            else {
                "status": "target_not_met",
                "target_recall": f"> {TARGET_RECALL:.0%}",
                "metrics": None,
            }
        ),
    }


def main():
    print("Loading training and validation datasets...")

    X_train, y_train, X_validation, y_validation = load_data()

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_validation)}")

    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())

    scale_pos_weight = negative_count / max(positive_count, 1)

    print(f"Training fraud samples: {positive_count}")
    print(f"Training legitimate samples: {negative_count}")
    print(f"XGBoost scale_pos_weight: {scale_pos_weight:.4f}")

    models = [
        ("Logistic Regression", build_logistic_pipeline()),
        (
            "Random Forest",
            Pipeline(
                steps=[
                    ("preprocess", build_preprocessor()),
                    ("clf", build_model()),
                ]
            ),
        ),
        (
            "XGBoost",
            build_xgboost_pipeline(scale_pos_weight),
        ),
    ]

    model_summaries = []
    all_threshold_results = []
    best_threshold_summaries = {}

    for name, pipeline in models:
        print(f"\nTraining {name}...")

        summary, threshold_results = evaluate_model(
            name,
            pipeline,
            X_train,
            y_train,
            X_validation,
            y_validation,
        )

        model_summaries.append(summary)
        all_threshold_results.extend(threshold_results)

        best_threshold_summaries[name] = summarize_best_thresholds(
            threshold_results
        )

        print("\nBaseline metrics at threshold 0.50:")
        print(json.dumps(summary, indent=2))

        print("\nThreshold policy summary:")
        print(
            json.dumps(
                best_threshold_summaries[name],
                indent=2,
            )
        )

    comparison_df = pd.DataFrame(model_summaries)
    threshold_df = pd.DataFrame(all_threshold_results)

    # Separate filenames preserve earlier comparison reports.
    comparison_csv = OUTPUT_DIR / "model_comparison_xgboost.csv"
    comparison_json = OUTPUT_DIR / "model_comparison_xgboost.json"
    threshold_csv = OUTPUT_DIR / "threshold_model_comparison_xgboost.csv"
    threshold_json = OUTPUT_DIR / "threshold_model_comparison_xgboost.json"

    comparison_df.to_csv(comparison_csv, index=False)
    threshold_df.to_csv(threshold_csv, index=False)

    comparison_json.write_text(
        json.dumps(model_summaries, indent=2),
        encoding="utf-8",
    )

    threshold_json.write_text(
        json.dumps(
            {
                "target_recall": TARGET_RECALL,
                "thresholds_tested": THRESHOLDS,
                "models": best_threshold_summaries,
                "all_threshold_results": all_threshold_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== MODEL COMPARISON AT THRESHOLD 0.50 ===")
    print(comparison_df.to_string(index=False))

    print("\n=== BEST THRESHOLD SUMMARIES ===")
    print(json.dumps(best_threshold_summaries, indent=2))

    print("\nSaved reports:")
    print(comparison_csv)
    print(comparison_json)
    print(threshold_csv)
    print(threshold_json)


if __name__ == "__main__":
    main()
