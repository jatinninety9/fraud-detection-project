"""
SHAP Explainability Module
============================
Generates SHAP-based explanations for the best fraud detection model:
summary plot, force plot, feature importance bar chart, and printed insights.
"""

import logging
import os
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "shap_plots")


def get_shap_explainer(model: Any, model_name: str, X_background: np.ndarray) -> shap.Explainer:
    """
    Create an appropriate SHAP explainer based on model type.

    Args:
        model: Trained model.
        model_name: Name of the model.
        X_background: Background dataset for the explainer.

    Returns:
        SHAP Explainer instance.
    """
    if model_name in ("Random Forest", "XGBoost"):
        logger.info("Using TreeExplainer for %s", model_name)
        return shap.TreeExplainer(model)
    elif model_name == "Logistic Regression":
        logger.info("Using LinearExplainer for %s", model_name)
        return shap.LinearExplainer(model, X_background)
    else:
        logger.info("Using KernelExplainer for %s (slower)", model_name)
        return shap.KernelExplainer(model.predict, shap.sample(X_background, 100))


def compute_shap_values(
    model: Any,
    model_name: str,
    X_test: pd.DataFrame,
    feature_names: List[str],
    max_samples: int = 500,
) -> Dict[str, Any]:
    """
    Compute SHAP values for the given model and test data.

    Args:
        model: Trained model.
        model_name: Model name string.
        X_test: Test feature matrix.
        feature_names: List of feature names.
        max_samples: Max samples for SHAP computation.

    Returns:
        Dictionary with SHAP values, explainer, and metadata.
    """
    logger.info("Computing SHAP values for %s (%d samples)...", model_name, min(len(X_test), max_samples))

    # Limit samples for speed
    if len(X_test) > max_samples:
        X_sample = X_test.iloc[:max_samples]
    else:
        X_sample = X_test

    explainer = get_shap_explainer(model, model_name, X_test)
    shap_values = explainer.shap_values(X_sample)

    # For binary classifiers, extract the fraud class SHAP values
    # Handle both list format and 3D array format
    if isinstance(shap_values, list) and len(shap_values) == 2:
        # Older SHAP: list of [class0_array, class1_array]
        shap_values_fraud = shap_values[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        # Newer SHAP: shape (n_samples, n_features, n_classes)
        shap_values_fraud = shap_values[:, :, 1]
    else:
        shap_values_fraud = shap_values

    return {
        "explainer": explainer,
        "shap_values": shap_values,
        "shap_values_fraud": shap_values_fraud,
        "X_sample": X_sample,
        "feature_names": feature_names,
    }


def generate_summary_plot(
    shap_result: Dict[str, Any],
    save_dir: str = OUTPUT_DIR,
) -> str:
    """Generate and save SHAP summary (beeswarm) plot."""
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "shap_summary.png")

    logger.info("Generating SHAP summary plot...")
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_result["shap_values_fraud"],
        shap_result["X_sample"],
        feature_names=shap_result["feature_names"],
        show=False,
        max_display=15,
    )
    plt.title("SHAP Summary — Feature Impact on Fraud Prediction", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("✅ Summary plot saved to %s", save_path)
    return save_path


def generate_feature_importance_bar(
    shap_result: Dict[str, Any],
    save_dir: str = OUTPUT_DIR,
) -> str:
    """Generate and save SHAP feature importance bar chart."""
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "shap_feature_importance.png")

    logger.info("Generating feature importance bar chart...")
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_result["shap_values_fraud"],
        shap_result["X_sample"],
        feature_names=shap_result["feature_names"],
        plot_type="bar",
        show=False,
        max_display=15,
    )
    plt.title("Feature Importance — Mean |SHAP Value|", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("✅ Feature importance chart saved to %s", save_path)
    return save_path


def generate_force_plot(
    shap_result: Dict[str, Any],
    sample_index: int = 0,
    save_dir: str = OUTPUT_DIR,
) -> str:
    """Generate and save a SHAP contribution bar chart for a single prediction."""
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "shap_force_plot.png")

    logger.info("Generating SHAP contribution plot for sample %d...", sample_index)

    shap_vals = shap_result["shap_values_fraud"]
    feature_names = shap_result["feature_names"]

    # Extract single sample SHAP values
    sample_shap = shap_vals[sample_index]
    if hasattr(sample_shap, 'values'):
        sample_shap = sample_shap.values
    sample_shap = np.array(sample_shap).flatten()

    # Create DataFrame and sort by absolute contribution
    contributions = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Value": sample_shap,
    })
    contributions["Abs"] = contributions["SHAP Value"].abs()
    contributions = contributions.nlargest(10, "Abs")

    # Plot horizontal bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#ff416c" if v > 0 else "#38ef7d" for v in contributions["SHAP Value"]]
    ax.barh(contributions["Feature"], contributions["SHAP Value"], color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("SHAP Value (Impact on Fraud Prediction)", fontsize=12)
    ax.set_title("SHAP Contributions — Individual Fraud Prediction", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    ax.axvline(x=0, color="white", linewidth=0.8, alpha=0.5)
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("white")
        spine.set_alpha(0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info("✅ Force plot saved to %s", save_path)
    return save_path


def get_top_fraud_indicators(
    shap_result: Dict[str, Any],
    top_n: int = 5,
) -> List[str]:
    """
    Get the top N features contributing to fraud predictions.

    Args:
        shap_result: SHAP computation results.
        top_n: Number of top features to return.

    Returns:
        List of top feature names.
    """
    mean_abs_shap = np.abs(shap_result["shap_values_fraud"]).mean(axis=0)
    feature_importance = pd.Series(mean_abs_shap, index=shap_result["feature_names"])
    top_features = feature_importance.nlargest(top_n)

    return list(top_features.index)


def get_transaction_risk_factors(
    model: Any,
    model_name: str,
    transaction: pd.DataFrame,
    X_background: pd.DataFrame,
    feature_names: List[str],
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """
    Get SHAP-based risk factors for a single transaction.

    Args:
        model: Trained model.
        model_name: Name of the model.
        transaction: Single transaction as DataFrame (1 row).
        X_background: Background data for explainer.
        feature_names: Feature names.
        top_n: Number of top risk factors.

    Returns:
        List of dicts with feature name and contribution.
    """
    explainer = get_shap_explainer(model, model_name, X_background)
    shap_vals = explainer.shap_values(transaction)

    if isinstance(shap_vals, list) and len(shap_vals) == 2:
        shap_vals = shap_vals[1]
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]

    if hasattr(shap_vals, 'ndim') and shap_vals.ndim > 1:
        shap_vals = shap_vals[0]

    shap_vals = np.array(shap_vals).flatten()

    feature_contributions = pd.Series(shap_vals, index=feature_names)
    top = feature_contributions.abs().nlargest(top_n)

    risk_factors = []
    for feat in top.index:
        risk_factors.append({
            "feature": feat,
            "contribution": round(float(feature_contributions[feat]), 4),
            "impact": "increases fraud risk" if feature_contributions[feat] > 0 else "decreases fraud risk",
        })

    return risk_factors


def run_shap_analysis(
    model: Any,
    model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: List[str],
    save_dir: str = OUTPUT_DIR,
) -> Dict[str, Any]:
    """
    Run the full SHAP analysis pipeline.

    Args:
        model: Best trained model.
        model_name: Name of the model.
        X_test: Test features.
        y_test: Test labels.
        feature_names: Feature names.
        save_dir: Directory to save plots.

    Returns:
        Dictionary with SHAP results and file paths.
    """
    logger.info("=" * 60)
    logger.info("RUNNING SHAP ANALYSIS FOR: %s", model_name)
    logger.info("=" * 60)

    # Compute SHAP values
    shap_result = compute_shap_values(model, model_name, X_test, feature_names)

    # Generate plots
    summary_path = generate_summary_plot(shap_result, save_dir)
    importance_path = generate_feature_importance_bar(shap_result, save_dir)

    # Find a fraud sample for force plot
    fraud_indices = y_test[y_test == 1].index
    if len(fraud_indices) > 0:
        # Find the fraud sample in our X_sample
        sample_idx = None
        for idx in fraud_indices:
            if idx in shap_result["X_sample"].index:
                pos = list(shap_result["X_sample"].index).index(idx)
                sample_idx = pos
                break
        if sample_idx is None:
            sample_idx = 0
    else:
        sample_idx = 0

    force_path = generate_force_plot(shap_result, sample_index=sample_idx, save_dir=save_dir)

    # Get top indicators
    top_indicators = get_top_fraud_indicators(shap_result)

    # Print insights
    print("\n" + "=" * 60)
    print("🔍 SHAP EXPLAINABILITY INSIGHTS")
    print("=" * 60)
    print(f"\n📊 Model analyzed: {model_name}")
    print(f"\n🚨 Top fraud indicators: {', '.join(top_indicators)}")
    print("\n📁 Generated plots:")
    print(f"   • Summary plot: {summary_path}")
    print(f"   • Feature importance: {importance_path}")
    print(f"   • Force plot: {force_path}")
    print("=" * 60)

    return {
        "shap_result": shap_result,
        "summary_plot": summary_path,
        "importance_plot": importance_path,
        "force_plot": force_path,
        "top_indicators": top_indicators,
    }


# ── Quick self-test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from data.load_data import generate_dataset, preprocess_data
    from models.train_models import train_all_models
    from models.evaluate_models import evaluate_all_models

    df = generate_dataset(n_samples=2000)
    data = preprocess_data(df)
    models = train_all_models(data)
    all_metrics, best_name = evaluate_all_models(models, data["X_test"], data["y_test"])

    run_shap_analysis(
        models[best_name], best_name,
        data["X_test"], data["y_test"],
        data["feature_names"],
    )
