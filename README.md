# Financial Fraud Risk Engine

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Risk%20Modeling-green)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![Status](https://img.shields.io/badge/Status-Portfolio%20MVP-purple)

</div>

A fraud-risk workflow for detecting suspicious transactions using **machine learning, cost-sensitive thresholding, data validation, explainability, reason codes, batch scoring, a Streamlit dashboard, and a FastAPI service**.

> **Important:** This project is a portfolio and research demo, not a production fraud detection system.
>
> The dataset is synthetic. Model predictions and reason codes are intended for demonstration and should not be used to make real financial decisions.

---

## Table of Contents

- [Project Overview](#project-overview)
- [What This Project Does](#what-this-project-does)
- [What This Project Does Not Do](#what-this-project-does-not-do)
- [Key Features](#key-features)
- [System Workflow](#system-workflow)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Synthetic Data Generator](#synthetic-data-generator)
- [Training and Evaluation](#training-and-evaluation)
- [Threshold Policy Artifacts](#threshold-policy-artifacts)
- [Batch Scoring](#batch-scoring)
- [Streamlit Dashboard](#streamlit-dashboard)
- [FastAPI](#fastapi)
- [Explainability and Reason Codes](#explainability-and-reason-codes)
- [Evaluation Metrics](#evaluation-metrics)
- [Visual Reports](#visual-reports)
- [Testing and CI](#testing-and-ci)
- [Code Quality](#code-quality)
- [Limitations](#limitations)
- [Responsible Use](#responsible-use)
- [Future Improvements](#future-improvements)
- [Tech Stack](#tech-stack)
- [Author](#author)
- [License](#license)

---

## Project Overview

Fraud detection is not only a classification problem. Fraud-risk workflows require careful handling of:

- Class imbalance
- False-positive costs
- Missed-fraud costs
- Model interpretability
- Data validation
- Threshold selection
- Human review capacity
- Batch scoring and triage

This project demonstrates an end-to-end fraud-risk workflow using synthetic transaction data.

It includes data preparation, model training, cost-sensitive evaluation, threshold search, policy artifacts, batch scoring, dashboard review, SHAP explainability, reason codes, and API-based predictions.

The goal is to demonstrate how a machine learning model can support transaction risk review.

---

## What This Project Does

This project can:

- Generate synthetic fraud transaction data.
- Prepare training, validation, and testing datasets.
- Train a fraud-risk model using a scikit-learn pipeline.
- Evaluate ROC-AUC, PR-AUC, Brier score, and classification metrics.
- Compare against baseline models.
- Search decision thresholds using cost-sensitive metrics.
- Generate threshold policy artifacts.
- Score new transaction CSV files.
- Validate input columns and transaction values.
- Generate fraud probabilities and review flags.
- Generate analyst-friendly reason codes.
- Display transaction risk information in a Streamlit dashboard.
- Display SHAP explanations for selected transactions.
- Provide single and batch transaction predictions through FastAPI.
- Run automated tests.

---

## What This Project Does Not Do

This project does not:

- Detect real fraud in production.
- Use real banking or payment-network data.
- Guarantee accurate fraud decisions.
- Replace human fraud analysts.
- Provide real-time streaming detection.
- Include live drift monitoring or automatic retraining.
- Prove performance on real-world fraud distributions.

A production fraud system would require stronger security, monitoring, compliance controls, audit logging, and expert validation.

---

## Key Features

- Synthetic fraud data generation.
- Machine learning pipeline.
- Data validation.
- Cost-sensitive threshold selection.
- ROC-AUC, PR-AUC, and Brier score evaluation.
- Baseline model comparisons.
- Threshold policy generation.
- Batch transaction scoring.
- Analyst-friendly reason codes.
- SHAP explainability.
- Interactive Streamlit dashboard.
- FastAPI prediction endpoints.
- Automated unit tests.

---

## System Workflow

```text
Synthetic Transaction Dataset
             |
             v
    Data Preparation
             |
             v
      Data Validation
             |
             v
      Model Training
             |
             v
    Model Evaluation
             |
             v
    Threshold Selection
             |
             v
       Batch Scoring
             |
       +-----+------+
       |            |
       v            v
 Streamlit       FastAPI
 Dashboard        Service
       |            |
       +-----+------+
             |
             v
     Risk Review and
     SHAP Explanations
```

---

## Project Structure

```text
Financial-Fraud-Risk-Engine/
│
├── data/
│   ├── raw/
│   │   └── synthetic_fraud_dataset.csv
│   └── processed/
│       ├── transactions_train.csv
│       └── transactions_test.csv
│
├── models/
│   ├── fraud_pipeline.joblib
│   └── threshold.json
│
├── reports/
│   ├── figures/
│   │   ├── confusion_matrix.png
│   │   ├── roc_curve.png
│   │   ├── pr_curve.png
│   │   ├── calibration_curve.png
│   │   ├── threshold_cost_curve.png
│   │   ├── threshold_tradeoffs.png
│   │   └── shap_summary.png
│   │
│   └── metrics/
│       ├── metrics.json
│       ├── evaluation_summary.json
│       ├── threshold_search.json
│       ├── threshold_search.csv
│       ├── threshold_policy.json
│       ├── threshold_policy.csv
│       └── threshold_policy.md
│
├── src/
│   ├── api.py
│   ├── config.py
│   ├── data_prep.py
│   ├── dashboard_utils.py
│   ├── evaluate.py
│   ├── explain.py
│   ├── features.py
│   ├── generate_synthetic_data.py
│   ├── reason_codes.py
│   ├── score_new_transactions.py
│   ├── threshold_policy.py
│   ├── train_model.py
│   └── validation.py
│
├── tests/
│   ├── test_app_dashboard.py
│   ├── test_dashboard_helpers.py
│   ├── test_evaluation_improvements.py
│   ├── test_explainability.py
│   ├── test_project_integrity.py
│   ├── test_reason_codes.py
│   ├── test_synthetic_data_generation.py
│   ├── test_threshold_policy.py
│   ├── test_validation_and_scoring.py
│   └── test_workflow_contracts.py
│
├── app.py
├── requirements.txt
├── pyproject.toml
├── README.md
└── LICENSE
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/AmirhosseinHonardoust/Financial-Fraud-Risk-Engine.git
cd Financial-Fraud-Risk-Engine
```

### 2. Create a Virtual Environment

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Requirements

```bash
pip install -r requirements.txt
```

---

## Quick Start

Run the workflow from the repository root:

```bash
python -m src.generate_synthetic_data --rows 3500 --fraud-rate 0.08 --label-noise 0.04 --seed 42 --output data/raw/synthetic_fraud_dataset.csv

python -m src.data_prep

python -m src.train_model

python -m src.evaluate

python -m src.score_new_transactions data/raw/synthetic_fraud_dataset.csv
```

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

Launch the FastAPI service:

```bash
python -m uvicorn src.api:app --reload
```

---

## Synthetic Data Generator

The project uses a synthetic fraud transaction dataset.

Dataset configuration:

| Property | Value |
|---|---:|
| Total transactions | 3,500 |
| Fraud rate | Approximately 7.86% |
| Label noise | 4% |
| Random seed | 42 |

The dataset includes transaction information such as:

- Transaction amount
- Transaction hour
- Device risk score
- IP risk score
- Transaction type
- Merchant category
- Country
- Fraud label

The generator creates overlapping transaction patterns and class imbalance to demonstrate fraud-risk evaluation.

**Note:** This is generated demonstration data, not real customer or banking information.

---

## Training and Evaluation

Prepare the data:

```bash
python -m src.data_prep
```

Train the model:

```bash
python -m src.train_model
```

Evaluate the model:

```bash
python -m src.evaluate
```

Evaluation outputs include:

```text
reports/metrics/metrics.json
reports/metrics/evaluation_summary.json
reports/metrics/threshold_search.json
reports/metrics/threshold_search.csv
reports/figures/roc_curve.png
reports/figures/pr_curve.png
reports/figures/calibration_curve.png
reports/figures/threshold_cost_curve.png
reports/figures/threshold_tradeoffs.png
reports/figures/confusion_matrix.png
```

---

## Threshold Policy Artifacts

Fraud thresholds affect how many transactions are flagged for review.

A lower threshold may catch more fraud cases but can also increase false positives. A higher threshold may reduce review volume but can miss more fraud cases.

The project generates threshold policy artifacts:

```text
reports/metrics/threshold_policy.json
reports/metrics/threshold_policy.csv
reports/metrics/threshold_policy.md
```

Policy candidates include:

| Policy | Purpose |
|---|---|
| `cost_optimized` | Minimizes configured false-positive and false-negative costs |
| `balanced_f1` | Balances precision and recall |
| `high_recall` | Prioritizes catching fraud cases |
| `high_precision` | Prioritizes reducing false positives |
| `review_capacity` | Considers the flagged transaction rate |

These policies are decision-support examples, not automatic financial decision rules.

---

## Batch Scoring

Score a transaction CSV file:

```bash
python -m src.score_new_transactions data/raw/synthetic_fraud_dataset.csv
```

The scoring process generates a scored CSV file.

The scored output includes:

| Column | Description |
|---|---|
| `fraud_probability` | Model-estimated fraud probability |
| `fraud_flag` | Model-generated review flag |
| `risk_band` | Risk category |
| `reason_codes` | Human-readable risk drivers |

The output is sorted by descending fraud probability.

A flagged transaction is a recommendation for review, not confirmation of fraud.

---

## Streamlit Dashboard

Launch the dashboard:

```bash
streamlit run app.py
```

The dashboard supports:

- Uploading transaction CSV files.
- Validating uploaded data.
- Adjusting the decision threshold.
- Viewing risk distribution.
- Reviewing high-risk transactions.
- Viewing transaction-level explanations.
- Displaying SHAP explanations.
- Viewing analyst-friendly reason codes.
- Downloading scored transaction CSV files.
- Viewing model metadata and threshold information.

The dashboard uses synthetic demonstration data and should not be treated as a production fraud monitoring system.

---

## FastAPI

The project provides a REST API for transaction risk scoring.

Start the API:

```bash
python -m uvicorn src.api:app --reload
```

The API runs locally at:

```text
http://127.0.0.1:8000
```

Open interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Available endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API home |
| GET | `/health` | Checks API and model health |
| POST | `/predict` | Predicts risk for one transaction |
| POST | `/predict/batch` | Predicts risk for multiple transactions |

The API validates incoming transaction fields and returns validation errors for invalid inputs.

The prediction response includes fraud probability, a review flag, and reason codes.

A review flag does not confirm that a transaction is fraudulent.

---

## Explainability and Reason Codes

The project includes two explanation layers.

### SHAP Explanations

SHAP is used to inspect how model features contribute to an individual prediction.

### Analyst Reason Codes

Reason codes provide short explanations for risk signals, such as:

```text
High device risk score
High IP risk score
Transaction amount is high compared with the scoring batch
Transaction occurred during unusual hours
Merchant category is higher risk in the demo data
```

Reason codes are heuristic explanations. They do not prove that a particular feature caused fraud.

---

## Evaluation Metrics

The evaluation layer includes metrics designed for imbalanced fraud-risk workflows.

| Metric | Why it matters |
|---|---|
| ROC-AUC | Measures ranking quality across thresholds |
| Average Precision / PR-AUC | Useful for imbalanced datasets |
| Brier Score | Measures probability quality |
| Precision | Measures how many flagged cases are actually fraud |
| Recall | Measures how many fraud cases are detected |
| False-positive rate | Measures legitimate transactions incorrectly flagged |
| Flagged rate | Estimates review workload |
| Cost | Represents configured false-positive and false-negative costs |

### Actual Model Results

The following results were obtained using the current synthetic fraud dataset.

| Metric | Validation | Test |
|---|---:|---:|
| ROC-AUC | 0.7208 | 0.7016 |
| Average Precision / PR-AUC | 0.2876 | 0.3814 |
| Brier Score | 0.1142 | 0.1157 |
| Selected Threshold | 0.28 | 0.28 |
| Precision | 13.73% | 11.74% |
| Recall | 78.05% | 70.73% |
| False-positive Rate | 41.53% | 45.04% |
| Flagged Rate | 44.38% | 47.05% |

> The decision threshold was selected using validation data only. Final performance was evaluated on a separate test dataset.
>
> The current model does not meet the target of 80% recall and 5% false-positive rate. These results are from synthetic data and are not a real-world banking performance benchmark.

---

## Visual Reports

The project generates visual reports for model evaluation and analysis.

### Model Evaluation Charts

- ROC Curve
- Precision-Recall Curve
- Confusion Matrix
- Calibration Curve
- Threshold Cost Curve
- Threshold Tradeoff Chart

These visual reports help understand model performance and threshold behavior.

### SHAP Report

A SHAP summary plot is generated to demonstrate feature contributions to model predictions.

---

## Testing and CI

Run automated tests from the repository root:

```bash
python -m pytest
```

The project test suite contains 42 tests.

The current local test run completed successfully:

```text
42 passed
```

Compile source files:

```bash
python -m compileall src app.py tests
```

The project also includes a GitHub Actions workflow for automated checks.

CI configuration:

```text
.github/workflows/ci.yml
```

---

## Code Quality

The project separates major responsibilities across modules:

| Module | Purpose |
|---|---|
| `src/generate_synthetic_data.py` | Generates synthetic fraud data |
| `src/data_prep.py` | Prepares transaction datasets |
| `src/features.py` | Builds preprocessing and model pipeline |
| `src/train_model.py` | Trains and saves the fraud model |
| `src/evaluate.py` | Evaluates metrics and thresholds |
| `src/threshold_policy.py` | Generates threshold policy artifacts |
| `src/score_new_transactions.py` | Scores transaction CSV files |
| `src/validation.py` | Validates input data |
| `src/reason_codes.py` | Generates analyst-friendly explanations |
| `src/dashboard_utils.py` | Provides dashboard helper functions |
| `src/explain.py` | Provides SHAP explanations |
| `src/api.py` | Provides FastAPI prediction endpoints |
| `app.py` | Runs the Streamlit dashboard |

---

## Limitations

This project has important limitations:

- The data is synthetic, not real financial data.
- Results do not prove real-world fraud detection performance.
- Reason codes are heuristic and not causal explanations.
- The dashboard is a demonstration, not a secure fraud operations platform.
- No live monitoring or drift detection is included.
- No real-time streaming inference is included.
- No compliance or fairness review is included.
- Threshold policies are examples, not business-approved rules.
- The current model does not meet the stated recall and false-positive-rate targets.

The project is intended as a portfolio demonstration of a fraud-risk workflow.

---

## Responsible Use

This repository is intended for:

- Learning fraud-risk modeling workflows.
- Demonstrating cost-sensitive evaluation.
- Practicing model validation and scoring.
- Showing explainability and dashboard design.
- Portfolio demonstration.

It should not be used as-is for:

- Real fraud decisions.
- Payment blocking.
- Account closure.
- Law-enforcement reporting.
- Credit or lending decisions.
- High-stakes automated decisions.

Any real deployment would require expert review, monitoring, governance, security controls, and compliance validation.

---

## Future Improvements

Potential next improvements:

- Add drift simulation and drift monitoring.
- Add calibration model comparison.
- Add time-based train/test split.
- Add reviewer feedback loop.
- Add Docker support.
- Add model card and data statement.
- Add fairness and subgroup analysis.
- Add model registry-style metadata.
- Add alerting and monitoring examples.
- Add richer transaction sequence features.

---

## Tech Stack

- Python
- pandas
- NumPy
- scikit-learn
- SciPy
- SHAP
- Streamlit
- FastAPI
- Uvicorn
- matplotlib
- joblib
- pytest
- GitHub Actions

---

## Author

**Amir Honardoust**

GitHub: [@AmirhosseinHonardoust](https://github.com/AmirhosseinHonardoust)

---

## License

This project is intended for educational and portfolio purposes.

If you use or modify this project, please keep the responsible-use notes and limitations clear.
