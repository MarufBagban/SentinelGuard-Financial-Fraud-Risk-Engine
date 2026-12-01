
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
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

from .config import RANDOM_STATE, TARGET_COL
from .features import build_preprocessor, build_model
from .imbalance_experiment import (
    apply_smote_to_training_data,
    build_logistic_pipeline,
    load_data,
)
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

THRESHOLDS = [
    round(value / 100, 2)
    for value in range(10, 95, 5)
]

TARGET_RECALL = 0.80


def build_smote_logistic_pipeline():
    return Pipeline(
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
    )


def build_smote_random_forest_pipeline():
    return Pipeline(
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
    )


def calculate_threshold_metrics(
    y_true,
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


def main():
    print("Loading training and validation data...")

    X_train, y_train, X_validation, y_validation = load_data()

    # Resample training data only.
    print("Applying SMOTENC to training data...")
    X_smote, y_smote = apply_smote_to_training_data(
        X_train,
        y_train,
    )

    experiments = [
        (
            "Logistic Regression - Class Weight",
            build_logistic_pipeline(),
            X_train,
            y_train,
        ),
        (
            "Logistic Regression - SMOTENC",
            build_smote_logistic_pipeline(),
            X_smote,
            y_smote,
        ),
        (
            "Random Forest - Class Weight",
            Pipeline(
                steps=[
                    ("preprocess", build_preprocessor()),
                    ("clf", build_model()),
                ]
            ),
            X_train,
            y_train,
        ),
        (
            "Random Forest - SMOTENC",
            build_smote_random_forest_pipeline(),
            X_smote,
            y_smote,
        ),
    ]

    all_results = []
    policy_summaries = {}

    for name, pipeline, X_fit, y_fit in experiments:
        print(f"\nTraining {name}...")

        pipeline.fit(X_fit, y_fit)

        probabilities = pipeline.predict_proba(X_validation)[:, 1]

        model_results = []

        for threshold in THRESHOLDS:
            metrics = calculate_threshold_metrics(
                y_validation,
                probabilities,
                threshold,
            )

            metrics["experiment"] = name
            metrics["roc_auc"] = float(
                roc_auc_score(y_validation, probabilities)
            )
            metrics["average_precision"] = float(
                average_precision_score(y_validation, probabilities)
            )

            all_results.append(metrics)
            model_results.append(metrics)

        best_f1 = max(
            model_results,
            key=lambda row: row["f1"],
        )

        high_recall_candidates = [
            row for row in model_results
            if row["recall"] > TARGET_RECALL
        ]

        best_high_recall = (
            min(
                high_recall_candidates,
                key=lambda row: (
                    row["false_positive_rate"],
                    -row["precision"],
                ),
            )
            if high_recall_candidates
            else None
        )

        policy_summaries[name] = {
            "best_f1": best_f1,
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

        print("\nBest F1:")
        print(json.dumps(best_f1, indent=2))

        print("\nHigh-recall policy:")
        print(json.dumps(policy_summaries[name], indent=2))

    results_df = pd.DataFrame(all_results)

    csv_path = OUTPUT_DIR / "imbalance_threshold_comparison.csv"
    json_path = OUTPUT_DIR / "imbalance_threshold_comparison.json"

    results_df.to_csv(csv_path, index=False)

    json_path.write_text(
        json.dumps(
            {
                "thresholds_tested": THRESHOLDS,
                "target_recall": TARGET_RECALL,
                "models": policy_summaries,
                "all_results": all_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== THRESHOLD COMPARISON ===")
    print(
        results_df[
            [
                "experiment",
                "threshold",
                "precision",
                "recall",
                "f1",
                "false_positive_rate",
                "flagged_rate",
            ]
        ].to_string(index=False)
    )

    print("\nSaved reports:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
