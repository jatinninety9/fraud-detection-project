#!/usr/bin/env python3
"""
Run Script — Fraud Detection System Orchestrator
===================================================
Trains models, evaluates them, runs SHAP analysis,
simulates transactions, and optionally launches the API & dashboard.

Usage:
    python run.py              # Train + evaluate + SHAP + simulate
    python run.py --api        # Also start FastAPI server
    python run.py --dashboard  # Also start Streamlit dashboard
    python run.py --all        # Run everything
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from typing import Dict

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Project root
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def step_generate_data() -> Dict:
    """Step 1: Generate and preprocess the dataset."""
    print("\n" + "=" * 60)
    print("📦 STEP 1: Generating & Preprocessing Data")
    print("=" * 60)

    from data.load_data import generate_dataset, preprocess_data

    csv_path = os.path.join(ROOT, "data", "transactions.csv")
    df = generate_dataset(save_path=csv_path)
    data = preprocess_data(df)

    print(f"✅ Dataset: {len(df)} transactions")
    print(f"✅ Features: {len(data['feature_names'])}")
    print(f"✅ Train: {data['X_train'].shape[0]} | Test: {data['X_test'].shape[0]}")

    return data


def step_train_models(data: Dict) -> Dict:
    """Step 2: Train all models."""
    print("\n" + "=" * 60)
    print("🧠 STEP 2: Training Models")
    print("=" * 60)

    from models.train_models import train_all_models

    models = train_all_models(data)
    print(f"✅ Trained {len(models)} models: {list(models.keys())}")

    return models


def step_evaluate_models(models: Dict, data: Dict) -> str:
    """Step 3: Evaluate models and select the best one."""
    print("\n" + "=" * 60)
    print("📊 STEP 3: Evaluating Models")
    print("=" * 60)

    from models.evaluate_models import evaluate_all_models, save_metrics
    from models.train_models import save_best_model

    all_metrics, best_name = evaluate_all_models(models, data["X_test"], data["y_test"])

    # Save metrics
    save_metrics(all_metrics, best_name, os.path.join(ROOT, "models"))

    # Save ROC data for dashboard
    roc_data = {}
    for name, m in all_metrics.items():
        roc_data[name] = {
            "fpr": m["fpr"],
            "tpr": m["tpr"],
            "auc": m["roc_auc"],
        }
    roc_path = os.path.join(ROOT, "models", "roc_data.json")
    with open(roc_path, "w") as f:
        json.dump(roc_data, f)

    # Save best model
    best_metrics = {
        k: v for k, v in all_metrics[best_name].items()
        if k not in ("fpr", "tpr", "y_pred", "y_scores")
    }
    save_best_model(
        models[best_name],
        best_name,
        data["scaler"],
        data["feature_names"],
        metrics=best_metrics,
        save_dir=os.path.join(ROOT, "models"),
    )

    return best_name


def step_shap_analysis(models: Dict, best_name: str, data: Dict):
    """Step 4: Run SHAP explainability analysis."""
    print("\n" + "=" * 60)
    print("🔬 STEP 4: SHAP Explainability Analysis")
    print("=" * 60)

    from explainability.shap_analysis import run_shap_analysis

    save_dir = os.path.join(ROOT, "outputs", "shap_plots")
    run_shap_analysis(
        models[best_name],
        best_name,
        data["X_test"],
        data["y_test"],
        data["feature_names"],
        save_dir=save_dir,
    )


def step_simulate_transactions(data: Dict):
    """Step 5: Run transaction simulation."""
    print("\n" + "=" * 60)
    print("🎲 STEP 5: Transaction Simulation")
    print("=" * 60)

    from models.train_models import load_best_model
    from simulator.transaction_simulator import simulate_and_predict

    artifact = load_best_model(os.path.join(ROOT, "models", "best_model.pkl"))
    simulate_and_predict(
        artifact["model"],
        artifact["model_name"],
        artifact["scaler"],
        artifact["feature_names"],
        n_transactions=20,
    )


def step_launch_api():
    """Step 6: Launch FastAPI server."""
    print("\n" + "=" * 60)
    print("🚀 STEP 6: Launching FastAPI Server")
    print("=" * 60)
    print("Starting server at http://localhost:8000")
    print("API docs: http://localhost:8000/docs")
    print("Press Ctrl+C to stop.\n")

    subprocess.run(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=ROOT,
    )


def step_launch_dashboard():
    """Step 7: Launch Streamlit dashboard."""
    print("\n" + "=" * 60)
    print("📊 STEP 7: Launching Streamlit Dashboard")
    print("=" * 60)
    print("Starting dashboard at http://localhost:8501")
    print("Press Ctrl+C to stop.\n")

    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
         "--server.port", "8501", "--server.headless", "true"],
        cwd=ROOT,
    )


def main():
    parser = argparse.ArgumentParser(
        description="🛡️ Fraud Detection System — Pipeline Runner"
    )
    parser.add_argument("--api", action="store_true", help="Launch FastAPI server after training")
    parser.add_argument("--dashboard", action="store_true", help="Launch Streamlit dashboard after training")
    parser.add_argument("--all", action="store_true", help="Run everything including API and dashboard")
    parser.add_argument("--skip-training", action="store_true", help="Skip training (use existing model)")
    args = parser.parse_args()

    print("\n" + "🛡️" * 30)
    print("   REAL-TIME CREDIT CARD FRAUD DETECTION SYSTEM")
    print("🛡️" * 30 + "\n")

    if not args.skip_training:
        # Core pipeline
        data = step_generate_data()
        models = step_train_models(data)
        best_name = step_evaluate_models(models, data)
        step_shap_analysis(models, best_name, data)
        step_simulate_transactions(data)
    else:
        print("⏩ Skipping training — using existing model.\n")

    print("\n" + "=" * 60)
    print("✅ PIPELINE COMPLETE")
    print("=" * 60)

    # Launch services
    if args.all or args.api:
        step_launch_api()
    elif args.all or args.dashboard:
        step_launch_dashboard()
    else:
        print("\n💡 Next steps:")
        print("   • Start API:       python run.py --api")
        print("   • Start Dashboard: python run.py --dashboard")
        print("   • Start Both:      python run.py --all")


if __name__ == "__main__":
    main()
