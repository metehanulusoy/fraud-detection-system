"""
Real-Time Fraud Detection Engine
Combines ML model scoring with rule-based alerts for production use.
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class FraudAlert:
    """Represents a fraud detection result."""
    transaction_id: str
    fraud_score: float
    is_fraud: bool
    risk_level: str  # LOW, MEDIUM, HIGH, CRITICAL
    action: str      # ALLOW, FLAG, REVIEW, BLOCK
    reasons: list = field(default_factory=list)
    ml_score: float = 0.0
    rule_flags: list = field(default_factory=list)


class FraudDetector:
    """
    Production fraud detection engine.
    Combines XGBoost ML scoring with rule-based checks.
    """

    # Configurable thresholds (would be in a config file in production)
    THRESHOLDS = {
        "ml_flag": 0.3,
        "ml_block": 0.7,
        "amount_ratio_flag": 5.0,
        "amount_ratio_block": 15.0,
        "velocity_1h_flag": 3,
        "velocity_1h_block": 5,
        "velocity_24h_flag": 10,
    }

    def __init__(self, models_dir: str):
        models_path = Path(models_dir)
        self.xgb_model = joblib.load(models_path / "xgb_fraud_model.pkl")
        self.iso_model = joblib.load(models_path / "isolation_forest.pkl")
        self.engineer = joblib.load(models_path / "feature_engineer.pkl")

    def _apply_rules(self, tx: dict) -> list:
        """Apply rule-based fraud checks."""
        flags = []
        t = self.THRESHOLDS

        # Amount anomaly
        amount_ratio = tx.get("amount", 0) / (tx.get("customer_avg_amount", 1) + 1)
        if amount_ratio > t["amount_ratio_block"]:
            flags.append(f"Amount {amount_ratio:.0f}x above customer average")
        elif amount_ratio > t["amount_ratio_flag"]:
            flags.append(f"Amount {amount_ratio:.1f}x above customer average")

        # Velocity checks
        tx_1h = tx.get("customer_tx_count_1h", 0)
        if tx_1h >= t["velocity_1h_block"]:
            flags.append(f"{tx_1h} transactions in 1 hour (velocity attack pattern)")
        elif tx_1h >= t["velocity_1h_flag"]:
            flags.append(f"{tx_1h} transactions in 1 hour (velocity spike)")

        tx_24h = tx.get("customer_tx_count_24h", 0)
        if tx_24h >= t["velocity_24h_flag"]:
            flags.append(f"{tx_24h} transactions in 24h (unusual volume)")

        # Temporal + amount composite
        hour = tx.get("hour_of_day", 12)
        if 0 <= hour <= 5 and amount_ratio > 3:
            flags.append(f"Unusual hour ({hour} AM) with high amount")

        # International + distance
        if tx.get("is_international", 0) and tx.get("distance_from_home", 0) > 1000:
            flags.append(f"International transaction {tx['distance_from_home']:.0f}km from home")

        # New card
        if tx.get("card_age_days", 365) < 7 and amount_ratio > 3:
            flags.append("New card (<7 days) with high amount transaction")

        return flags

    def score(self, transaction: dict) -> FraudAlert:
        """
        Score a single transaction.
        Returns FraudAlert with score, decision, and reasons.
        """
        tx_id = transaction.get("transaction_id", "UNKNOWN")

        # ML scoring
        df = pd.DataFrame([transaction])
        X = self.engineer.transform(df)

        ml_score = float(self.xgb_model.predict_proba(X)[0][1])
        iso_score = float(self.iso_model.decision_function(X)[0])
        iso_anomaly = self.iso_model.predict(X)[0] == -1

        # Rule-based flags
        rule_flags = self._apply_rules(transaction)

        # Combine scores (weighted ensemble)
        # Isolation Forest anomaly boosts the score
        combined_score = ml_score
        if iso_anomaly:
            combined_score = min(1.0, combined_score + 0.15)
        if len(rule_flags) >= 3:
            combined_score = min(1.0, combined_score + 0.10)

        # Determine risk level and action
        if combined_score >= 0.8:
            risk_level, action = "CRITICAL", "BLOCK"
        elif combined_score >= 0.6:
            risk_level, action = "HIGH", "BLOCK"
        elif combined_score >= 0.3:
            risk_level, action = "MEDIUM", "REVIEW"
        else:
            risk_level, action = "LOW", "ALLOW"

        # Override: critical rules force BLOCK
        if len(rule_flags) >= 4:
            action = "BLOCK"
            if risk_level not in ("CRITICAL",):
                risk_level = "HIGH"

        # Compile reasons
        reasons = rule_flags.copy()
        if ml_score > 0.5:
            reasons.insert(0, f"ML model fraud probability: {ml_score:.0%}")
        if iso_anomaly:
            reasons.append("Anomaly detected by Isolation Forest")

        if not reasons and combined_score < 0.3:
            reasons = ["Transaction appears normal"]

        return FraudAlert(
            transaction_id=tx_id,
            fraud_score=round(combined_score, 4),
            is_fraud=combined_score >= 0.5,
            risk_level=risk_level,
            action=action,
            reasons=reasons,
            ml_score=round(ml_score, 4),
            rule_flags=rule_flags,
        )

    def score_batch(self, transactions: list[dict]) -> list[FraudAlert]:
        """Score multiple transactions."""
        return [self.score(tx) for tx in transactions]


if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    detector = FraudDetector(str(project_root / "models"))

    # Test: normal transaction
    normal_tx = {
        "transaction_id": "TXN_NORMAL",
        "amount": 150.0,
        "merchant_category": "grocery",
        "hour_of_day": 14,
        "day_of_week": 3,
        "is_international": 0,
        "is_online": 0,
        "customer_avg_amount": 200.0,
        "customer_tx_count_24h": 2,
        "customer_tx_count_1h": 0,
        "distance_from_home": 5.0,
        "days_since_last_tx": 1.5,
        "card_age_days": 500,
    }

    # Test: suspicious transaction
    fraud_tx = {
        "transaction_id": "TXN_SUSPECT",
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

    for tx in [normal_tx, fraud_tx]:
        alert = detector.score(tx)
        print(f"\n{'='*50}")
        print(f"Transaction: {alert.transaction_id}")
        print(f"Fraud Score: {alert.fraud_score}")
        print(f"Risk Level:  {alert.risk_level}")
        print(f"Action:      {alert.action}")
        print(f"Reasons:")
        for r in alert.reasons:
            print(f"  - {r}")
