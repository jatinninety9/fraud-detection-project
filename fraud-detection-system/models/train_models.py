"""
Model Training Module
======================
Trains multiple ML models for fraud detection and saves the best one.
Models: Logistic Regression, Random Forest, XGBoost, Isolation Forest.
"""

import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except (ImportError, Exception) as e:
    XGBOOST_AVAILABLE = False
    XGBClassifier = None  # type: ignore
    logging.getLogger(__name__).warning("XGBoost not available: %s. Skipping XGBoost.", e)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
MODEL_DIR = os.path.join(os.path.dirname(__file__))


def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weights: Dict[int, float],
) -> LogisticRegression:
    """Train Logistic Regression with class weights."""
    logger.info("Training Logistic Regression...")
    model = LogisticRegression(
        class_weight=class_weights,
        max_iter=1000,
        random_state=RANDOM_STATE,
        solver="lbfgs",
        C=1.0,
    )
    model.fit(X_train, y_train)
    logger.info("✅ Logistic Regression trained.")
    return model


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weights: Dict[int, float],
) -> RandomForestClassifier:
    """Train Random Forest with class weights on SMOTE-resampled data."""
    logger.info("Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight=class_weights,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    logger.info("✅ Random Forest trained.")
    return model


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weights: Dict[int, float],
) -> Any:
    """Train XGBoost with scale_pos_weight on SMOTE-resampled data."""
    if not XGBOOST_AVAILABLE:
        logger.warning("⚠️ XGBoost not available. Skipping.")
        return None
    scale_pos_weight = class_weights.get(1, 1.0) / class_weights.get(0, 1.0)
    logger.info("Training XGBoost (scale_pos_weight=%.2f)...", scale_pos_weight)
    model = XGBClassifier(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        use_label_encoder=False,
    )
    model.fit(X_train, y_train)
    logger.info("✅ XGBoost trained.")
    return model


def train_isolation_forest(
    X_train: np.ndarray,
    contamination: float = 0.02,
) -> IsolationForest:
    """Train Isolation Forest for unsupervised anomaly detection."""
    logger.info("Training Isolation Forest (contamination=%.3f)...", contamination)
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train)
    logger.info("✅ Isolation Forest trained.")
    return model


def train_all_models(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Train all models and return them in a dictionary.

    Args:
        data: Preprocessed data dictionary from load_data.preprocess_data().

    Returns:
        Dictionary mapping model names to trained model objects.
    """
    logger.info("=" * 60)
    logger.info("TRAINING ALL MODELS")
    logger.info("=" * 60)

    models = {}

    # 1. Logistic Regression — original scaled data + class weights
    models["Logistic Regression"] = train_logistic_regression(
        data["X_train"], data["y_train"], data["class_weights"]
    )

    # 2. Random Forest — SMOTE data + class weights
    models["Random Forest"] = train_random_forest(
        data["X_train_smote"], data["y_train_smote"], data["class_weights"]
    )

    # 3. XGBoost — SMOTE data + scale_pos_weight
    xgb_model = train_xgboost(
        data["X_train_smote"], data["y_train_smote"], data["class_weights"]
    )
    if xgb_model is not None:
        models["XGBoost"] = xgb_model

    # 4. Isolation Forest — original scaled data (unsupervised)
    models["Isolation Forest"] = train_isolation_forest(
        data["X_train"], contamination=0.02
    )

    logger.info("=" * 60)
    logger.info("ALL %d MODELS TRAINED SUCCESSFULLY", len(models))
    logger.info("=" * 60)

    return models


def save_best_model(
    model: Any,
    model_name: str,
    scaler: Any,
    feature_names: List[str],
    metrics: Optional[Dict] = None,
    save_dir: str = MODEL_DIR,
) -> str:
    """
    Save the best model, scaler, feature names, and metadata.

    Args:
        model: Trained model object.
        model_name: Name of the model.
        scaler: Fitted StandardScaler.
        feature_names: List of feature names.
        metrics: Optional evaluation metrics dict.
        save_dir: Directory to save artifacts.

    Returns:
        Path to the saved model file.
    """
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, "best_model.pkl")

    artifact = {
        "model": model,
        "model_name": model_name,
        "scaler": scaler,
        "feature_names": feature_names,
        "metrics": metrics or {},
        "date_trained": datetime.now().isoformat(),
        "n_features": len(feature_names),
    }

    joblib.dump(artifact, model_path)
    logger.info("✅ Best model '%s' saved to %s", model_name, model_path)
    return model_path


def load_best_model(model_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load the saved best model artifact.

    Args:
        model_path: Path to the model file. Defaults to models/best_model.pkl.

    Returns:
        Dictionary with model, scaler, feature_names, and metadata.
    """
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, "best_model.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Train models first.")

    artifact = joblib.load(model_path)
    logger.info("✅ Loaded model '%s' from %s", artifact["model_name"], model_path)
    return artifact


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from data.load_data import generate_dataset, preprocess_data

    df = generate_dataset()
    data = preprocess_data(df)
    models = train_all_models(data)
    print(f"\n✅ Trained {len(models)} models: {list(models.keys())}")
