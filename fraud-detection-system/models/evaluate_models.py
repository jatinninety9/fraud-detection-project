"""
Model Evaluation Module
========================
Evaluates all trained models with precision, recall, F1, ROC-AUC,
and confusion matrices. Automatically selects the best model.
"""

import json
import logging
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = os.path.dirname(__file__)


def evaluate_single_model(
    model: Any,
    model_name: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """
    Evaluate a single model and return metrics.

    Args:
        model: Trained model object.
        model_name: Name identifier.
        X_test: Test features.
        y_test: True labels.

    Returns:
        Dictionary with all evaluation metrics.
    """
    # Handle Isolation Forest differently (unsupervised)
    if isinstance(model, IsolationForest):
        raw_preds = model.predict(X_test)
        # IsolationForest: -1 = anomaly (fraud), 1 = normal
        y_pred = np.where(raw_preds == -1, 1, 0)
        # Use decision_function for scoring (negate so higher = more anomalous)
        y_scores = -model.decision_function(X_test)
    else:
        y_pred = model.predict(X_test)
        y_scores = model.predict_proba(X_test)[:, 1]

    # Compute metrics
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_test, y_scores)
        fpr, tpr, thresholds = roc_curve(y_test, y_scores)
    except ValueError:
        roc_auc = 0.0
        fpr, tpr, thresholds = np.array([0, 1]), np.array([0, 1]), np.array([0.5])

    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "model_name": model_name,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "confusion_matrix": cm.tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "y_pred": y_pred.tolist(),
        "y_scores": y_scores.tolist(),
    }

    return metrics


def evaluate_all_models(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[Dict[str, Dict], str]:
    """
    Evaluate all models, print comparison table, and select the best.

    Args:
        models: Dictionary of model_name -> trained model.
        X_test: Test features.
        y_test: True labels.

    Returns:
        Tuple of (all_metrics dict, best_model_name).
    """
    logger.info("=" * 60)
    logger.info("EVALUATING ALL MODELS")
    logger.info("=" * 60)

    all_metrics: Dict[str, Dict] = {}

    for name, model in models.items():
        metrics = evaluate_single_model(model, name, X_test, y_test)
        all_metrics[name] = metrics
        logger.info(
            "%s → Precision: %.4f | Recall: %.4f | F1: %.4f | ROC-AUC: %.4f",
            name, metrics["precision"], metrics["recall"], metrics["f1_score"], metrics["roc_auc"],
        )

    # ── Print comparison table ─────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("MODEL COMPARISON TABLE")
    print("=" * 80)
    print(f"{'Model':<25} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'ROC-AUC':>10}")
    print("-" * 80)
    for name, m in all_metrics.items():
        print(f"{name:<25} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1_score']:>10.4f} {m['roc_auc']:>10.4f}")
    print("=" * 80)

    # ── Print confusion matrices ───────────────────────────────────────────
    print("\nCONFUSION MATRICES")
    print("-" * 40)
    for name, m in all_metrics.items():
        cm = np.array(m["confusion_matrix"])
        print(f"\n{name}:")
        print(f"  TN={cm[0][0]:>5}  FP={cm[0][1]:>5}")
        print(f"  FN={cm[1][0]:>5}  TP={cm[1][1]:>5}")

    # ── Select best model (prioritize recall, then ROC-AUC) ───────────────
    best_name = select_best_model(all_metrics)
    best = all_metrics[best_name]
    print(f"\n🏆 BEST MODEL: {best_name}")
    print(f"   Recall: {best['recall']:.4f} | ROC-AUC: {best['roc_auc']:.4f}")

    return all_metrics, best_name


def select_best_model(all_metrics: Dict[str, Dict]) -> str:
    """
    Select the best model prioritizing recall, then ROC-AUC.

    Args:
        all_metrics: Dictionary of model metrics.

    Returns:
        Name of the best model.
    """
    # Sort by recall (desc), then ROC-AUC (desc)
    ranked = sorted(
        all_metrics.items(),
        key=lambda x: (x[1]["recall"], x[1]["roc_auc"]),
        reverse=True,
    )
    return ranked[0][0]


def save_metrics(
    all_metrics: Dict[str, Dict],
    best_model_name: str,
    save_dir: str = MODEL_DIR,
) -> str:
    """
    Save evaluation metrics to a JSON file.

    Args:
        all_metrics: All model metrics.
        best_model_name: Name of the best model.
        save_dir: Directory to save metrics.json.

    Returns:
        Path to saved file.
    """
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "metrics.json")

    # Strip large arrays for compact JSON
    compact_metrics = {}
    for name, m in all_metrics.items():
        compact_metrics[name] = {
            k: v for k, v in m.items()
            if k not in ("fpr", "tpr", "y_pred", "y_scores")
        }

    output = {
        "best_model": best_model_name,
        "metrics": compact_metrics,
    }

    with open(save_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("✅ Metrics saved to %s", save_path)
    return save_path


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from data.load_data import generate_dataset, preprocess_data
    from models.train_models import train_all_models

    df = generate_dataset()
    data = preprocess_data(df)
    models = train_all_models(data)
    all_metrics, best_name = evaluate_all_models(models, data["X_test"], data["y_test"])
    save_metrics(all_metrics, best_name)
