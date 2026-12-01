
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from .config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
)
from .feature_engineering import add_engineered_features


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer for numeric and categorical features."""
    preprocessor = ColumnTransformer(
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

    return preprocessor


def build_model() -> RandomForestClassifier:
    """Build a class-balanced Random Forest fraud classifier."""
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    return model


def build_pipeline() -> Pipeline:
    """
    Build the complete pipeline:
    feature engineering -> preprocessing -> classification.
    """
    feature_engineering = FunctionTransformer(
        add_engineered_features,
        validate=False,
    )

    preprocessor = build_preprocessor()
    model = build_model()

    pipeline = Pipeline(
        steps=[
            ("feature_engineering", feature_engineering),
            ("preprocess", preprocessor),
            ("clf", model),
        ]
    )

    return pipeline
