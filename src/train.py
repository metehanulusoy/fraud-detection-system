"""
Fraud Detection Model Training Pipeline
Trains XGBoost classifier + Isolation Forest ensemble
with specialized handling for extreme class imbalance.
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)

from features import FraudFeatureEngineer


def train_xgboost(X_train, y_train, X_val, y_val):
    """Train XGBoost with SMOTE for imbalanced fraud detection."""
    # Apply SMOTE
    smote = SMOTETomek(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print(f"  After SMOTE: {len(y_resampled)} samples (fraud: {y_resampled.sum()})")

    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1,  # Already balanced by SMOTE
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_resampled, y_resampled,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    return model


def train_isolation_forest(X_train):
    """Train Isolation Forest for anomaly detection (unsupervised)."""
    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )
    iso_forest.fit(X_train)
    return iso_forest


def evaluate_model(model, X, y, model_name="Model"):
    """Evaluate with fraud-specific metrics."""
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "auc_roc": round(roc_auc_score(y, y_prob), 4),
        "auc_pr": round(average_precision_score(y, y_prob), 4),
        "precision": round(precision_score(y, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y, y_pred, zero_division=0), 4),
    }

    # False positive rate (critical for fraud: too many false alarms = bad UX)
    fp = ((y_pred == 1) & (y == 0)).sum()
    tn = ((y_pred == 0) & (y == 0)).sum()
    metrics["false_positive_rate"] = round(fp / (fp + tn + 1e-10), 4)

    print(f"\n  {model_name} Results:")
    for k, v in metrics.items():
        print(f"    {k:25s}: {v}")

    return metrics


def main():
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data"
    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)

    print("=" * 60)
    print("FRAUD DETECTION MODEL TRAINING")
    print("=" * 60)

    # Load data
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    fraud_rate = train_df["is_fraud"].mean()
    print(f"\nDataset: {len(train_df)} transactions, fraud rate: {fraud_rate:.2%}")

    # Feature engineering
    print("\nEngineering features...")
    engineer = FraudFeatureEngineer()
    X_train, y_train = engineer.fit_transform(train_df)
    X_test = engineer.transform(test_df)
    y_test = test_df["is_fraud"].values

    print(f"Features: {X_train.shape[1]}")

    # Split train for validation
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
    )

    # --- Train XGBoost ---
    print("\n--- Training XGBoost (Supervised) ---")
    xgb_model = train_xgboost(X_tr, y_tr, X_val, y_val)
    xgb_metrics = evaluate_model(xgb_model, X_test, y_test, "XGBoost")

    # --- Train Isolation Forest ---
    print("\n--- Training Isolation Forest (Unsupervised) ---")
    iso_model = train_isolation_forest(X_train[y_train == 0])  # Train on legit only

    iso_scores = iso_model.decision_function(X_test)
    iso_preds = iso_model.predict(X_test)
    iso_fraud_flags = (iso_preds == -1).astype(int)

    iso_recall = recall_score(y_test, iso_fraud_flags, zero_division=0)
    iso_precision = precision_score(y_test, iso_fraud_flags, zero_division=0)
    print(f"\n  Isolation Forest Results:")
    print(f"    Precision: {iso_precision:.4f}")
    print(f"    Recall:    {iso_recall:.4f}")

    # --- Save Artifacts ---
    print("\nSaving artifacts...")
    joblib.dump(xgb_model, models_dir / "xgb_fraud_model.pkl")
    joblib.dump(iso_model, models_dir / "isolation_forest.pkl")
    joblib.dump(engineer, models_dir / "feature_engineer.pkl")

    metadata = {
        "training_date": datetime.now().isoformat(),
        "n_samples": len(train_df),
        "n_features": X_train.shape[1],
        "feature_names": engineer.feature_names,
        "fraud_rate": round(fraud_rate, 4),
        "xgboost_metrics": xgb_metrics,
        "isolation_forest_metrics": {
            "precision": round(iso_precision, 4),
            "recall": round(iso_recall, 4),
        },
    }

    with open(models_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nArtifacts saved to {models_dir}/")
    print("Done!")


if __name__ == "__main__":
    main()
