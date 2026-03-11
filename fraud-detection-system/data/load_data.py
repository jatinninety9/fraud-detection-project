"""
Data Loading and Preprocessing Module
======================================
Generates a simulated credit card fraud dataset with realistic features
and handles preprocessing including scaling, encoding, and class imbalance.
"""

import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
FRAUD_RATE = 0.02  # ~2% fraud rate (realistic imbalance)
N_SAMPLES = 10_000

MERCHANT_CATEGORIES = [
    "grocery", "gas_station", "online_electronics", "restaurant",
    "travel", "entertainment", "healthcare", "clothing", "utilities", "atm"
]

LOCATIONS = ["domestic", "foreign", "online"]


def generate_dataset(
    n_samples: int = N_SAMPLES,
    fraud_rate: float = FRAUD_RATE,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate a simulated credit card transaction dataset.

    Args:
        n_samples: Total number of transactions to generate.
        fraud_rate: Proportion of fraudulent transactions.
        save_path: Optional path to save the CSV file.

    Returns:
        DataFrame with transaction features and a binary 'fraud' label.
    """
    np.random.seed(RANDOM_STATE)
    logger.info("Generating simulated dataset with %d samples (%.1f%% fraud rate)...", n_samples, fraud_rate * 100)

    n_fraud = int(n_samples * fraud_rate)
    n_legit = n_samples - n_fraud

    # ── Legitimate transactions ────────────────────────────────────────────
    legit = pd.DataFrame({
        "amount": np.random.lognormal(mean=3.5, sigma=1.0, size=n_legit).clip(1, 5000),
        "merchant_category": np.random.choice(MERCHANT_CATEGORIES, size=n_legit, p=[
            0.20, 0.12, 0.08, 0.15, 0.05, 0.10, 0.08, 0.10, 0.07, 0.05
        ]),
        "location": np.random.choice(LOCATIONS, size=n_legit, p=[0.75, 0.10, 0.15]),
        "hour_of_day": np.random.normal(loc=14, scale=4, size=n_legit).clip(0, 23).astype(int),
        "day_of_week": np.random.randint(0, 7, size=n_legit),
        "time_since_last_txn": np.random.exponential(scale=12, size=n_legit).clip(0.1, 168),
        "avg_daily_spend": np.random.lognormal(mean=4.5, sigma=0.5, size=n_legit).clip(20, 1000),
        "transaction_count_24h": np.random.poisson(lam=3, size=n_legit).clip(0, 20),
        "distance_from_home": np.random.exponential(scale=15, size=n_legit).clip(0, 200),
        "is_foreign": 0,
        "is_weekend": 0,
        "fraud": 0,
    })

    # ── Fraudulent transactions ────────────────────────────────────────────
    fraud = pd.DataFrame({
        "amount": np.random.lognormal(mean=6.5, sigma=1.2, size=n_fraud).clip(100, 25000),
        "merchant_category": np.random.choice(MERCHANT_CATEGORIES, size=n_fraud, p=[
            0.05, 0.05, 0.30, 0.05, 0.20, 0.10, 0.02, 0.05, 0.03, 0.15
        ]),
        "location": np.random.choice(LOCATIONS, size=n_fraud, p=[0.20, 0.50, 0.30]),
        "hour_of_day": np.random.choice([0, 1, 2, 3, 4, 22, 23], size=n_fraud),
        "day_of_week": np.random.randint(0, 7, size=n_fraud),
        "time_since_last_txn": np.random.exponential(scale=2, size=n_fraud).clip(0.1, 48),
        "avg_daily_spend": np.random.lognormal(mean=4.2, sigma=0.4, size=n_fraud).clip(20, 500),
        "transaction_count_24h": np.random.poisson(lam=8, size=n_fraud).clip(1, 30),
        "distance_from_home": np.random.exponential(scale=200, size=n_fraud).clip(50, 5000),
        "is_foreign": 0,
        "is_weekend": 0,
        "fraud": 1,
    })

    # Combine
    df = pd.concat([legit, fraud], ignore_index=True)

    # Derive binary flags
    df["is_foreign"] = (df["location"] == "foreign").astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Shuffle
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    logger.info(
        "Dataset generated: %d total | %d legit (%.1f%%) | %d fraud (%.1f%%)",
        len(df), n_legit, (1 - fraud_rate) * 100, n_fraud, fraud_rate * 100,
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        df.to_csv(save_path, index=False)
        logger.info("Dataset saved to %s", save_path)

    return df


def preprocess_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
) -> Dict:
    """
    Preprocess the dataset: encode categoricals, scale numerics, split,
    and create resampled variants for handling class imbalance.

    Args:
        df: Raw dataset DataFrame.
        test_size: Fraction to hold out for testing.

    Returns:
        Dictionary containing all data variants, scaler, and metadata.
    """
    logger.info("Preprocessing data...")

    # ── One-hot encode categorical features ────────────────────────────────
    df_encoded = pd.get_dummies(df, columns=["merchant_category", "location"], drop_first=True)

    # Separate features and target
    X = df_encoded.drop(columns=["fraud"])
    y = df_encoded["fraud"]
    feature_names = list(X.columns)

    # ── Train / Test split (stratified) ────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    # ── Scale numeric features ─────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_names, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_names, index=X_test.index)

    # ── SMOTE oversampling ─────────────────────────────────────────────────
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
    logger.info("SMOTE resampling: %d → %d samples", len(X_train_scaled), len(X_train_smote))

    # ── Random undersampling ──────────────────────────────────────────────
    rus = RandomUnderSampler(random_state=RANDOM_STATE)
    X_train_rus, y_train_rus = rus.fit_resample(X_train_scaled, y_train)
    logger.info("RandomUnderSampler: %d → %d samples", len(X_train_scaled), len(X_train_rus))

    # ── Compute class weights ──────────────────────────────────────────────
    classes = np.array([0, 1])
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
    logger.info("Class weights: %s", class_weights)

    return {
        # Original scaled data
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        # SMOTE resampled
        "X_train_smote": X_train_smote,
        "y_train_smote": y_train_smote,
        # Random undersampled
        "X_train_rus": X_train_rus,
        "y_train_rus": y_train_rus,
        # Metadata
        "scaler": scaler,
        "feature_names": feature_names,
        "class_weights": class_weights,
    }


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = generate_dataset()
    data = preprocess_data(df)
    print(f"\n✅ Features ({len(data['feature_names'])}): {data['feature_names']}")
    print(f"✅ Train shape: {data['X_train'].shape}")
    print(f"✅ Test  shape: {data['X_test'].shape}")
    print(f"✅ SMOTE shape: {data['X_train_smote'].shape}")
    print(f"✅ RUS   shape: {data['X_train_rus'].shape}")
    print(f"✅ Class weights: {data['class_weights']}")
