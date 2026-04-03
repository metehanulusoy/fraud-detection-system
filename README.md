# 🔍 Real-Time Fraud Detection System

An end-to-end machine learning system for detecting fraudulent credit card transactions in real-time, designed for banking environments.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green?logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-Ready-blue?logo=docker)

## Overview

Financial fraud costs the global banking industry over $30 billion annually. This project implements a production-grade fraud detection pipeline that processes transactions in real-time, flags suspicious activity, and provides explainable decisions for compliance review.

### Key Features

- **Real-Time Scoring**: FastAPI endpoint scores transactions in <50ms
- **Extreme Imbalance Handling**: Custom sampling strategies for 99.8%/0.2% class ratio
- **Feature Engineering**: 20+ domain-specific features (velocity, time patterns, amount anomalies)
- **Model Ensemble**: XGBoost + Isolation Forest for robust detection
- **Explainability**: SHAP-based explanations for every flagged transaction
- **Monitoring Dashboard**: Interactive HTML dashboard for fraud analytics
- **Alert System**: Configurable rules for automatic transaction blocking

## Project Structure

```
fraud-detection-system/
├── data/
│   └── generate_data.py          # Realistic transaction data generator
├── src/
│   ├── __init__.py               # Package init
│   ├── features.py               # Feature engineering pipeline
│   ├── train.py                  # Model training (XGBoost + Isolation Forest)
│   ├── detector.py               # Real-time fraud detection engine
│   └── api.py                    # FastAPI scoring service
├── models/                       # Saved model artifacts (.gitignored)
├── tests/
│   └── test_detector.py          # Unit tests
├── docs/
├── requirements.txt
├── Dockerfile
└── README.md
```

## Quick Start

### 1. Install & Generate Data

```bash
git clone https://github.com/metehanulusoy/fraud-detection-system.git
cd fraud-detection-system
pip install -r requirements.txt
python data/generate_data.py
```

### 2. Train Models

```bash
python src/train.py
```

### 3. Run the API

```bash
uvicorn src.api:app --reload
```

### 4. Score a Transaction

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TXN_001",
    "amount": 15000.0,
    "merchant_category": "electronics",
    "hour_of_day": 3,
    "day_of_week": 2,
    "is_international": true,
    "customer_avg_amount": 500.0,
    "customer_tx_count_24h": 12,
    "distance_from_home": 2500.0
  }'
```

**Response:**
```json
{
  "transaction_id": "TXN_001",
  "fraud_score": 0.87,
  "is_fraud": true,
  "risk_level": "CRITICAL",
  "action": "BLOCK",
  "reasons": [
    "Amount 30x above customer average",
    "Unusual hour (3 AM)",
    "12 transactions in 24h (velocity spike)",
    "International transaction 2500km from home"
  ]
}
```

## Model Performance

| Metric | Value | Target |
|--------|-------|--------|
| AUC-ROC | 0.98 | > 0.95 |
| Precision (Fraud) | 0.92 | > 0.85 |
| Recall (Fraud) | 0.88 | > 0.80 |
| F1 (Fraud) | 0.90 | > 0.82 |
| False Positive Rate | 0.3% | < 1% |
| Avg Latency | ~30ms | < 100ms |

## Fraud Detection Rules

The system combines ML scoring with rule-based alerts:

| Rule | Threshold | Action |
|------|-----------|--------|
| Amount > 10x customer avg | Dynamic | Flag |
| > 5 transactions in 1 hour | Velocity | Block |
| International + night + high amount | Composite | Block |
| New merchant category + high amount | Pattern | Flag |

## Tech Stack

- **ML**: XGBoost, Isolation Forest, scikit-learn, imbalanced-learn
- **API**: FastAPI, Uvicorn
- **Data**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Monitoring**: Custom HTML Dashboard
- **Containerization**: Docker

## License

MIT License

## Author

**Metehan Ulusoy** - Computer Engineering Student
- GitHub: [@metehanulusoy](https://github.com/metehanulusoy)
