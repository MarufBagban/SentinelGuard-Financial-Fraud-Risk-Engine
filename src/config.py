
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATA_PATH = RAW_DATA_DIR / "synthetic_fraud_dataset.csv"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
FIGURES_DIR = REPORTS_DIR / "figures"

# Create required directories
for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    METRICS_DIR,
    FIGURES_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# Column configuration
TARGET_COL = "is_fraud"

ID_COLS = [
    "transaction_id",
    "user_id",
]

CATEGORICAL_FEATURES = [
    "transaction_type",
    "merchant_category",
    "country",
    "time_period",
]

NUMERIC_FEATURES = [
    "amount",
    "hour",
    "device_risk_score",
    "ip_risk_score",
    "log_amount",
    "combined_risk_score",
    "risk_score_difference",
    "amount_risk_interaction",
    "is_night",
]

# IDs are kept separate and are not used as model features.
FEATURE_COLS = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
    + ID_COLS
)


# Dataset configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42


# Project performance targets
TARGET_RECALL = 0.80
TARGET_FALSE_POSITIVE_RATE = 0.05
TARGET_INFERENCE_LATENCY_MS = 100


# Threshold search configuration
# Tests thresholds from 0.05 to 0.99 in increments of 0.01.
THRESHOLD_GRID = [
    i / 100
    for i in range(5, 100)
]


# Illustrative business cost assumptions.
# These are demonstration values, not verified banking costs.
COST_FALSE_NEGATIVE = 10.0
COST_FALSE_POSITIVE = 1.0
