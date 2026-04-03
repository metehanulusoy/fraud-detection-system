"""
Feature Engineering for Fraud Detection
Creates domain-specific features that capture fraud patterns:
- Velocity features (transaction frequency anomalies)
- Amount anomalies (deviation from customer behavior)
- Temporal patterns (unusual hours, rapid succession)
- Geographic anomalies (distance from typical location)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, Optional


class FraudFeatureEngineer:
    """
    Feature engineering pipeline for transaction fraud detection.
    Implements banking-domain features used in production fraud systems.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders: dict = {}
        self.feature_names: list = []
        self._is_fitted = False

    def _encode_categoricals(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Encode categorical features."""
        cat_cols = ["merchant_category"]

        for col in cat_cols:
            if col in df.columns:
                if fit:
                    le = LabelEncoder()
                    df[col + "_encoded"] = le.fit_transform(df[col].astype(str))
                    self.label_encoders[col] = le
                else:
                    le = self.label_encoders[col]
                    # Handle unseen categories
                    known = set(le.classes_)
                    df[col + "_encoded"] = df[col].apply(
                        lambda x: le.transform([x])[0] if x in known else -1
                    )
                df = df.drop(columns=[col])

        return df

    def _create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create fraud-detection-specific features."""
        df = df.copy()

        # --- Amount Anomaly Features ---
        # How much this transaction deviates from customer's average
        df["amount_ratio"] = (df["amount"] / (df["customer_avg_amount"] + 1)).round(3)
        df["amount_deviation"] = ((df["amount"] - df["customer_avg_amount"]) / (df["customer_avg_amount"] + 1)).round(3)
        df["is_high_amount"] = (df["amount_ratio"] > 5).astype(int)
        df["is_very_high_amount"] = (df["amount_ratio"] > 10).astype(int)

        # --- Velocity Features ---
        # Rapid transaction patterns indicate card testing or velocity attacks
        df["velocity_24h"] = df["customer_tx_count_24h"]
        df["velocity_1h"] = df["customer_tx_count_1h"]
        df["high_velocity"] = (df["customer_tx_count_1h"] >= 3).astype(int)
        df["rapid_succession"] = (df["days_since_last_tx"] < 0.01).astype(int)  # < ~15 minutes

        # --- Temporal Features ---
        df["is_night"] = ((df["hour_of_day"] >= 0) & (df["hour_of_day"] <= 5)).astype(int)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["night_high_amount"] = (df["is_night"] & df["is_high_amount"]).astype(int)

        # --- Geographic Features ---
        df["far_from_home"] = (df["distance_from_home"] > 200).astype(int)
        df["international_high_amount"] = (df["is_international"] & df["is_high_amount"]).astype(int)

        # --- Card Features ---
        df["new_card"] = (df["card_age_days"] < 30).astype(int)
        df["new_card_high_amount"] = (df["new_card"] & df["is_high_amount"]).astype(int)

        # --- Composite Risk Score (rule-based) ---
        df["rule_risk_score"] = (
            df["is_high_amount"] * 0.25
            + df["high_velocity"] * 0.20
            + df["is_night"] * 0.10
            + df["is_international"] * 0.15
            + df["far_from_home"] * 0.15
            + df["is_online"] * 0.05
            + df["new_card"] * 0.10
        ).round(3)

        return df

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Full feature engineering pipeline for training."""
        df = df.copy()

        # Save and remove non-feature columns
        target = df["is_fraud"].values
        df = df.drop(columns=["transaction_id", "is_fraud"])

        # Feature engineering
        df = self._encode_categoricals(df, fit=True)
        df = self._create_domain_features(df)

        self.feature_names = df.columns.tolist()
        features = self.scaler.fit_transform(df)
        self._is_fitted = True

        return features, target

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted pipeline."""
        if not self._is_fitted:
            raise RuntimeError("Not fitted. Call fit_transform() first.")

        df = df.copy()
        drop_cols = [c for c in ["transaction_id", "is_fraud"] if c in df.columns]
        df = df.drop(columns=drop_cols)

        df = self._encode_categoricals(df, fit=False)
        df = self._create_domain_features(df)

        return self.scaler.transform(df[self.feature_names])


if __name__ == "__main__":
    from pathlib import Path

    data_dir = Path(__file__).parent.parent / "data"
    train_df = pd.read_csv(data_dir / "train.csv")

    engineer = FraudFeatureEngineer()
    X, y = engineer.fit_transform(train_df)

    print(f"Features: {X.shape[1]}")
    print(f"Feature names: {engineer.feature_names}")
    print(f"Fraud samples: {y.sum()} / {len(y)} ({y.mean():.2%})")
