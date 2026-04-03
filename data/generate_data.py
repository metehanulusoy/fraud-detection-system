"""
Synthetic Transaction Data Generator
Generates realistic credit card transaction data with fraud patterns
commonly seen in Turkish banking (card-not-present, velocity attacks, etc.)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta


def generate_transaction_data(n_transactions: int = 50000, fraud_ratio: float = 0.02, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic transaction data with realistic fraud patterns.
    Fraud ratio ~2% reflects real-world banking data.
    """
    np.random.seed(seed)

    n_fraud = int(n_transactions * fraud_ratio)
    n_legit = n_transactions - n_fraud

    # --- Legitimate Transactions ---
    legit = pd.DataFrame({
        "amount": np.random.lognormal(mean=4.5, sigma=1.2, size=n_legit).clip(1, 50000),
        "merchant_category": np.random.choice(
            ["grocery", "restaurant", "gas", "online_shopping", "electronics", "travel", "healthcare", "entertainment"],
            size=n_legit,
            p=[0.25, 0.15, 0.10, 0.20, 0.08, 0.07, 0.08, 0.07],
        ),
        "hour_of_day": np.random.choice(range(24), size=n_legit, p=[
            0.01, 0.005, 0.005, 0.005, 0.01, 0.015, 0.03, 0.05,
            0.06, 0.07, 0.08, 0.08, 0.09, 0.08, 0.07, 0.06,
            0.05, 0.05, 0.04, 0.04, 0.03, 0.03, 0.02, 0.02,
        ]),
        "day_of_week": np.random.choice(range(7), size=n_legit),
        "is_international": np.random.choice([0, 1], size=n_legit, p=[0.95, 0.05]),
        "is_online": np.random.choice([0, 1], size=n_legit, p=[0.60, 0.40]),
        "customer_avg_amount": np.random.lognormal(mean=4.5, sigma=0.8, size=n_legit).clip(10, 20000),
        "customer_tx_count_24h": np.random.poisson(2, size=n_legit).clip(0, 15),
        "customer_tx_count_1h": np.random.poisson(0.3, size=n_legit).clip(0, 5),
        "distance_from_home": np.random.exponential(20, size=n_legit).clip(0, 500),
        "days_since_last_tx": np.random.exponential(1, size=n_legit).clip(0, 30),
        "card_age_days": np.random.uniform(30, 3650, size=n_legit),
        "is_fraud": 0,
    })

    # --- Fraudulent Transactions (distinct patterns) ---
    fraud = pd.DataFrame({
        "amount": np.random.lognormal(mean=6.5, sigma=1.5, size=n_fraud).clip(100, 200000),
        "merchant_category": np.random.choice(
            ["electronics", "online_shopping", "travel", "jewelry", "cash_advance"],
            size=n_fraud,
            p=[0.30, 0.30, 0.15, 0.15, 0.10],
        ),
        "hour_of_day": np.random.choice(range(24), size=n_fraud, p=[
            0.08, 0.08, 0.09, 0.09, 0.07, 0.05, 0.03, 0.02,
            0.02, 0.02, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03,
            0.03, 0.03, 0.03, 0.03, 0.03, 0.04, 0.05, 0.03,
        ]),
        "day_of_week": np.random.choice(range(7), size=n_fraud),
        "is_international": np.random.choice([0, 1], size=n_fraud, p=[0.40, 0.60]),
        "is_online": np.random.choice([0, 1], size=n_fraud, p=[0.20, 0.80]),
        "customer_avg_amount": np.random.lognormal(mean=4.0, sigma=0.8, size=n_fraud).clip(10, 15000),
        "customer_tx_count_24h": np.random.poisson(6, size=n_fraud).clip(0, 30),
        "customer_tx_count_1h": np.random.poisson(3, size=n_fraud).clip(0, 15),
        "distance_from_home": np.random.exponential(500, size=n_fraud).clip(0, 10000),
        "days_since_last_tx": np.random.exponential(0.1, size=n_fraud).clip(0, 5),
        "card_age_days": np.random.uniform(1, 1000, size=n_fraud),
        "is_fraud": 1,
    })

    # Combine and shuffle
    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)

    # Add transaction IDs
    df.insert(0, "transaction_id", [f"TXN_{i:06d}" for i in range(len(df))])

    # Round amounts
    df["amount"] = df["amount"].round(2)
    df["customer_avg_amount"] = df["customer_avg_amount"].round(2)
    df["distance_from_home"] = df["distance_from_home"].round(1)
    df["days_since_last_tx"] = df["days_since_last_tx"].round(2)

    return df


if __name__ == "__main__":
    output_dir = Path(__file__).parent

    train_df = generate_transaction_data(n_transactions=50000, seed=42)
    test_df = generate_transaction_data(n_transactions=10000, seed=99)

    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    fraud_rate = train_df["is_fraud"].mean()
    print(f"Training: {len(train_df)} transactions, fraud rate: {fraud_rate:.2%}")
    print(f"Test:     {len(test_df)} transactions")
    print(f"Saved to {output_dir}")
