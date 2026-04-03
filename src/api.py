"""
Fraud Detection REST API
Real-time transaction scoring endpoint for banking middleware.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


app = FastAPI(
    title="Fraud Detection API",
    description="Real-time credit card fraud detection for banking systems",
    version="1.0.0",
)

# Load detector
MODEL_DIR = Path(__file__).parent.parent / "models"
detector = None

try:
    from detector import FraudDetector
    detector = FraudDetector(str(MODEL_DIR))
    LOADED = True
except Exception as e:
    print(f"Warning: {e}")
    LOADED = False


class Transaction(BaseModel):
    transaction_id: str = "TXN_001"
    amount: float = Field(..., gt=0)
    merchant_category: str = "grocery"
    hour_of_day: int = Field(12, ge=0, le=23)
    day_of_week: int = Field(3, ge=0, le=6)
    is_international: int = Field(0, ge=0, le=1)
    is_online: int = Field(0, ge=0, le=1)
    customer_avg_amount: float = Field(500.0, gt=0)
    customer_tx_count_24h: int = Field(2, ge=0)
    customer_tx_count_1h: int = Field(0, ge=0)
    distance_from_home: float = Field(10.0, ge=0)
    days_since_last_tx: float = Field(1.0, ge=0)
    card_age_days: float = Field(365, ge=0)

    class Config:
        json_schema_extra = {
            "example": {
                "transaction_id": "TXN_001",
                "amount": 15000.0,
                "merchant_category": "electronics",
                "hour_of_day": 3,
                "day_of_week": 2,
                "is_international": 1,
                "is_online": 1,
                "customer_avg_amount": 500.0,
                "customer_tx_count_24h": 12,
                "customer_tx_count_1h": 5,
                "distance_from_home": 2500.0,
                "days_since_last_tx": 0.001,
                "card_age_days": 5,
            }
        }


class FraudResponse(BaseModel):
    transaction_id: str
    fraud_score: float
    is_fraud: bool
    risk_level: str
    action: str
    reasons: list[str]
    scored_at: str


@app.get("/health")
def health():
    return {"status": "healthy" if LOADED else "degraded", "model_loaded": LOADED}


@app.post("/score", response_model=FraudResponse)
def score_transaction(tx: Transaction):
    """Score a single transaction for fraud risk."""
    if not LOADED:
        raise HTTPException(503, "Model not loaded. Run training first.")

    alert = detector.score(tx.model_dump())

    return FraudResponse(
        transaction_id=alert.transaction_id,
        fraud_score=alert.fraud_score,
        is_fraud=alert.is_fraud,
        risk_level=alert.risk_level,
        action=alert.action,
        reasons=alert.reasons,
        scored_at=datetime.utcnow().isoformat(),
    )


@app.post("/score-batch")
def score_batch(transactions: list[Transaction]):
    """Score multiple transactions in batch."""
    if not LOADED:
        raise HTTPException(503, "Model not loaded.")

    results = []
    for tx in transactions:
        alert = detector.score(tx.model_dump())
        results.append(FraudResponse(
            transaction_id=alert.transaction_id,
            fraud_score=alert.fraud_score,
            is_fraud=alert.is_fraud,
            risk_level=alert.risk_level,
            action=alert.action,
            reasons=alert.reasons,
            scored_at=datetime.utcnow().isoformat(),
        ))
    return results
