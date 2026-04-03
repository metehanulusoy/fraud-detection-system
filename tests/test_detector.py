"""
Tests for Fraud Detection System.
Run: pytest tests/test_detector.py -v
"""

import pytest

try:
    from fastapi.testclient import TestClient
    from src.api import app
    client = TestClient(app)
    AVAILABLE = True
except Exception:
    AVAILABLE = False


NORMAL_TX = {
    "transaction_id": "TEST_NORMAL",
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

FRAUD_TX = {
    "transaction_id": "TEST_FRAUD",
    "amount": 25000.0,
    "merchant_category": "electronics",
    "hour_of_day": 2,
    "day_of_week": 1,
    "is_international": 1,
    "is_online": 1,
    "customer_avg_amount": 300.0,
    "customer_tx_count_24h": 15,
    "customer_tx_count_1h": 8,
    "distance_from_home": 3000.0,
    "days_since_last_tx": 0.001,
    "card_age_days": 3,
}


@pytest.mark.skipif(not AVAILABLE, reason="Model not trained")
class TestScoreEndpoint:
    def test_normal_tx_returns_200(self):
        r = client.post("/score", json=NORMAL_TX)
        assert r.status_code == 200

    def test_normal_tx_low_risk(self):
        r = client.post("/score", json=NORMAL_TX)
        data = r.json()
        assert data["risk_level"] in ["LOW", "MEDIUM"]
        assert data["fraud_score"] < 0.5

    def test_fraud_tx_high_risk(self):
        r = client.post("/score", json=FRAUD_TX)
        data = r.json()
        assert data["risk_level"] in ["HIGH", "CRITICAL"]
        assert data["fraud_score"] > 0.5

    def test_fraud_tx_blocked(self):
        r = client.post("/score", json=FRAUD_TX)
        data = r.json()
        assert data["action"] == "BLOCK"

    def test_response_has_reasons(self):
        r = client.post("/score", json=FRAUD_TX)
        data = r.json()
        assert len(data["reasons"]) > 0

    def test_fraud_score_in_range(self):
        r = client.post("/score", json=NORMAL_TX)
        assert 0 <= r.json()["fraud_score"] <= 1

    def test_batch_scoring(self):
        r = client.post("/score-batch", json=[NORMAL_TX, FRAUD_TX])
        assert r.status_code == 200
        assert len(r.json()) == 2
