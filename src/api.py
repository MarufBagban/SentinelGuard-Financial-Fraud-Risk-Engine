
from __future__ import annotations

import json

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .score_new_transactions import (
    load_model_and_threshold,
    score_dataframe,
)
from .validation import DataValidationError


app = FastAPI(
    title="SentinelGuard Fraud Detection API",
    description=(
        "API for predicting fraudulent transactions "
        "using the SentinelGuard machine learning model."
    ),
    version="1.0.0",
)


# Load the trained model and threshold once when the API starts.
try:
    MODEL, THRESHOLD = load_model_and_threshold()
except (FileNotFoundError, ValueError, KeyError) as exc:
    raise RuntimeError(
        f"Could not initialize SentinelGuard API: {exc}"
    ) from exc


class TransactionInput(BaseModel):
    """Input schema for a single transaction."""

    amount: float = Field(ge=0)
    hour: int = Field(ge=0, le=23)

    device_risk_score: float = Field(ge=0, le=1)
    ip_risk_score: float = Field(ge=0, le=1)

    transaction_type: str = Field(min_length=1)
    merchant_category: str = Field(min_length=1)
    country: str = Field(min_length=1)


class BatchTransactionInput(BaseModel):
    """Input schema for multiple transactions."""

    transactions: list[TransactionInput] = Field(
        min_length=1,
        max_length=500,
    )


@app.get("/")
def home():
    """API information."""
    return {
        "project": "SentinelGuard",
        "message": "Fraud Detection API is running.",
        "version": "1.0.0",
        "documentation": "/docs",
    }


@app.get("/health")
def health_check():
    """Check API and model status."""
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "decision_threshold": THRESHOLD,
    }


def run_scoring(transactions: list[dict]) -> dict:
    """Run the existing SentinelGuard scoring pipeline."""

    try:
        input_df = pd.DataFrame(transactions)

        scored_df = score_dataframe(
            input_df,
            threshold=THRESHOLD,
            model=MODEL,
        )

        # Convert pandas values into JSON-compatible records.
        records = json.loads(
            scored_df.to_json(orient="records")
        )

        flagged_count = int(scored_df["fraud_flag"].sum())

        return {
            "success": True,
            "total_transactions": len(records),
            "flagged_transactions": flagged_count,
            "decision_threshold": THRESHOLD,
            "results": records,
        }

    except DataValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while scoring transactions.",
        ) from exc


@app.post("/predict")
def predict_transaction(transaction: TransactionInput):
    """Predict fraud risk for one transaction."""

    return run_scoring([
        transaction.model_dump()
    ])


@app.post("/predict/batch")
def predict_batch(batch: BatchTransactionInput):
    """Predict fraud risk for multiple transactions."""

    transactions = [
        transaction.model_dump()
        for transaction in batch.transactions
    ]

    return run_scoring(transactions)
