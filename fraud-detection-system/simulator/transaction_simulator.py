"""
Transaction Simulator Module
==============================
Generates realistic fake credit card transactions and runs them
through the trained fraud detection model for prediction.
"""

import logging
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
MERCHANT_CATEGORIES = [
    "grocery", "gas_station", "online_electronics", "restaurant",
    "travel", "entertainment", "healthcare", "clothing", "utilities", "atm"
]
LOCATIONS = ["domestic", "foreign", "online"]


def generate_single_transaction(fraud_probability: float = 0.15) -> Dict[str, Any]:
    """
    Generate a single simulated transaction.

    Args:
        fraud_probability: Probability of generating a fraudulent transaction.

    Returns:
        Dictionary with transaction features.
    """
    is_fraud = np.random.random() < fraud_probability

    if is_fraud:
        txn = {
            "amount": round(float(np.clip(np.random.lognormal(6.5, 1.2), 100, 25000)), 2),
            "merchant_category": np.random.choice(
                MERCHANT_CATEGORIES,
                p=[0.05, 0.05, 0.30, 0.05, 0.20, 0.10, 0.02, 0.05, 0.03, 0.15],
            ),
            "location": np.random.choice(LOCATIONS, p=[0.20, 0.50, 0.30]),
            "hour_of_day": int(np.random.choice([0, 1, 2, 3, 4, 22, 23])),
            "day_of_week": int(np.random.randint(0, 7)),
            "time_since_last_txn": round(float(np.clip(np.random.exponential(2), 0.1, 48)), 2),
            "avg_daily_spend": round(float(np.clip(np.random.lognormal(4.2, 0.4), 20, 500)), 2),
            "transaction_count_24h": int(np.clip(np.random.poisson(8), 1, 30)),
            "distance_from_home": round(float(np.clip(np.random.exponential(200), 50, 5000)), 2),
        }
    else:
        txn = {
            "amount": round(float(np.clip(np.random.lognormal(3.5, 1.0), 1, 5000)), 2),
            "merchant_category": np.random.choice(
                MERCHANT_CATEGORIES,
                p=[0.20, 0.12, 0.08, 0.15, 0.05, 0.10, 0.08, 0.10, 0.07, 0.05],
            ),
            "location": np.random.choice(LOCATIONS, p=[0.75, 0.10, 0.15]),
            "hour_of_day": int(np.clip(np.random.normal(14, 4), 0, 23)),
            "day_of_week": int(np.random.randint(0, 7)),
            "time_since_last_txn": round(float(np.clip(np.random.exponential(12), 0.1, 168)), 2),
            "avg_daily_spend": round(float(np.clip(np.random.lognormal(4.5, 0.5), 20, 1000)), 2),
            "transaction_count_24h": int(np.clip(np.random.poisson(3), 0, 20)),
            "distance_from_home": round(float(np.clip(np.random.exponential(15), 0, 200)), 2),
        }

    # Derived features
    txn["is_foreign"] = 1 if txn["location"] == "foreign" else 0
    txn["is_weekend"] = 1 if txn["day_of_week"] >= 5 else 0

    return txn


def generate_batch_transactions(
    n_transactions: int = 20,
    fraud_probability: float = 0.15,
) -> List[Dict[str, Any]]:
    """
    Generate a batch of simulated transactions.

    Args:
        n_transactions: Number of transactions to generate.
        fraud_probability: Probability of each being fraudulent.

    Returns:
        List of transaction dictionaries.
    """
    logger.info("Generating %d simulated transactions...", n_transactions)
    return [generate_single_transaction(fraud_probability) for _ in range(n_transactions)]


def prepare_transaction_for_model(
    transaction: Dict[str, Any],
    feature_names: List[str],
    scaler: Any,
) -> pd.DataFrame:
    """
    Convert a raw transaction dict into a model-ready feature vector.

    Args:
        transaction: Raw transaction dictionary.
        feature_names: Expected feature names (from training).
        scaler: Fitted StandardScaler.

    Returns:
        Scaled DataFrame row ready for prediction.
    """
    # One-hot encode merchant_category and location
    row = {}

    # Numeric features
    for feat in ["amount", "hour_of_day", "day_of_week", "time_since_last_txn",
                 "avg_daily_spend", "transaction_count_24h", "distance_from_home",
                 "is_foreign", "is_weekend"]:
        row[feat] = transaction.get(feat, 0)

    # One-hot encode merchant_category
    for cat in MERCHANT_CATEGORIES:
        col = f"merchant_category_{cat}"
        row[col] = 1 if transaction.get("merchant_category") == cat else 0

    # One-hot encode location
    for loc in LOCATIONS:
        col = f"location_{loc}"
        row[col] = 1 if transaction.get("location") == loc else 0

    # Create DataFrame with correct columns
    df = pd.DataFrame([row])

    # Ensure all expected features are present (fill missing with 0)
    for feat in feature_names:
        if feat not in df.columns:
            df[feat] = 0

    # Reorder to match training features
    df = df[feature_names]

    # Scale
    df_scaled = pd.DataFrame(scaler.transform(df), columns=feature_names)

    return df_scaled


def predict_transaction(
    model: Any,
    transaction_features: pd.DataFrame,
    model_name: str = "",
) -> Dict[str, Any]:
    """
    Run prediction on a prepared transaction.

    Args:
        model: Trained model.
        transaction_features: Preprocessed feature DataFrame.
        model_name: Model name for logging.

    Returns:
        Dictionary with prediction results.
    """
    from sklearn.ensemble import IsolationForest

    if isinstance(model, IsolationForest):
        raw_pred = model.predict(transaction_features)
        prediction = 1 if raw_pred[0] == -1 else 0
        score = float(-model.decision_function(transaction_features)[0])
        # Normalize to 0-1 range (approximate)
        fraud_probability = min(max((score + 0.5) / 1.0, 0.0), 1.0)
    else:
        proba = model.predict_proba(transaction_features)
        fraud_probability = float(proba[0][1])
        prediction = 1 if fraud_probability >= 0.5 else 0

    # Determine confidence level
    if fraud_probability >= 0.8 or fraud_probability <= 0.2:
        confidence = "High"
    elif fraud_probability >= 0.6 or fraud_probability <= 0.4:
        confidence = "Medium"
    else:
        confidence = "Low"

    return {
        "fraud_probability": round(fraud_probability, 4),
        "prediction": "Fraud" if prediction == 1 else "Legitimate",
        "prediction_binary": prediction,
        "confidence_level": confidence,
    }


def simulate_and_predict(
    model: Any,
    model_name: str,
    scaler: Any,
    feature_names: List[str],
    n_transactions: int = 20,
    fraud_probability: float = 0.15,
) -> pd.DataFrame:
    """
    Generate simulated transactions, predict fraud, and display results.

    Args:
        model: Trained best model.
        model_name: Model name.
        scaler: Fitted scaler.
        feature_names: Feature names.
        n_transactions: Number of transactions to simulate.
        fraud_probability: Probability of fraud in simulation.

    Returns:
        DataFrame with transactions and predictions.
    """
    logger.info("=" * 60)
    logger.info("SIMULATING %d TRANSACTIONS", n_transactions)
    logger.info("=" * 60)

    transactions = generate_batch_transactions(n_transactions, fraud_probability)
    results = []

    for i, txn in enumerate(transactions, 1):
        features = prepare_transaction_for_model(txn, feature_names, scaler)
        prediction = predict_transaction(model, features, model_name)

        results.append({
            "ID": i,
            "Amount": f"${txn['amount']:,.2f}",
            "Merchant": txn["merchant_category"],
            "Location": txn["location"],
            "Hour": txn["hour_of_day"],
            "Fraud Prob": f"{prediction['fraud_probability']:.2%}",
            "Prediction": prediction["prediction"],
            "Confidence": prediction["confidence_level"],
        })

    df_results = pd.DataFrame(results)

    # Print results table
    print("\n" + "=" * 120)
    print("TRANSACTION SIMULATION RESULTS")
    print(f"Model: {model_name}")
    print("=" * 120)
    print(df_results.to_string(index=False))
    print("=" * 120)

    # Summary stats
    fraud_count = sum(1 for r in results if r["Prediction"] == "Fraud")
    print(f"\n📊 Summary: {fraud_count}/{n_transactions} flagged as fraud ({fraud_count/n_transactions:.1%})")
    print("=" * 120)

    return df_results


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from models.train_models import load_best_model

    try:
        artifact = load_best_model()
        simulate_and_predict(
            artifact["model"],
            artifact["model_name"],
            artifact["scaler"],
            artifact["feature_names"],
            n_transactions=20,
        )
    except FileNotFoundError:
        print("❌ No trained model found. Run training first.")
