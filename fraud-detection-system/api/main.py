"""
FastAPI Backend — Fraud Detection API
=======================================
REST API for real-time fraud prediction with SHAP-based explainability.

Endpoints:
    POST /predict-fraud  — Predict fraud for a single transaction
    GET  /model-info     — Get info about the trained model
"""

import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from api.schemas import (
    ErrorResponse,
    ModelInfoResponse,
    PredictionResponse,
    RiskFactor,
    TransactionInput,
)
from explainability.shap_analysis import get_transaction_risk_factors
from models.train_models import load_best_model
from simulator.transaction_simulator import (
    predict_transaction,
    prepare_transaction_for_model,
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ── Global model state ────────────────────────────────────────────────────────
model_artifact: Dict[str, Any] = {}
X_background: pd.DataFrame = None  # type: ignore


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    global model_artifact, X_background
    try:
        model_path = os.path.join(PROJECT_ROOT, "models", "best_model.pkl")
        model_artifact = load_best_model(model_path)
        logger.info("✅ Model loaded successfully: %s", model_artifact["model_name"])

        # Create background data for SHAP
        import numpy as np
        n_features = len(model_artifact["feature_names"])
        X_background = pd.DataFrame(
            np.zeros((100, n_features)),
            columns=model_artifact["feature_names"],
        )
    except Exception as e:
        logger.error("❌ Failed to load model: %s", str(e))
        logger.warning("API will start but predictions won't work until model is trained.")
    yield
    logger.info("Shutting down API...")


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="🛡️ Fraud Detection API",
    description="Real-time credit card fraud detection with ML and explainable AI.",
    version="1.0.0",
    lifespan=lifespan,
    responses={500: {"model": ErrorResponse}},
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Health"])
async def root():
    """Health check endpoint."""
    return {
        "status": "ok",
        "service": "Fraud Detection API",
        "model_loaded": bool(model_artifact),
    }


@app.post(
    "/predict-fraud",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict fraud for a transaction",
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def predict_fraud(transaction: TransactionInput):
    """
    Predict whether a credit card transaction is fraudulent.

    Returns fraud probability, binary prediction, confidence level,
    and top risk factors identified by SHAP.
    """
    if not model_artifact:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train the model first using run.py.",
        )

    try:
        # Build transaction dict
        txn_dict = transaction.model_dump()

        # Auto-derive binary flags if not provided
        if txn_dict.get("is_foreign") is None:
            txn_dict["is_foreign"] = 1 if txn_dict["location"] == "foreign" else 0
        if txn_dict.get("is_weekend") is None:
            txn_dict["is_weekend"] = 1 if txn_dict["day_of_week"] >= 5 else 0

        # Prepare features
        features = prepare_transaction_for_model(
            txn_dict,
            model_artifact["feature_names"],
            model_artifact["scaler"],
        )

        # Predict
        result = predict_transaction(
            model_artifact["model"],
            features,
            model_artifact["model_name"],
        )

        # Get SHAP risk factors
        try:
            risk_factors = get_transaction_risk_factors(
                model_artifact["model"],
                model_artifact["model_name"],
                features,
                X_background,
                model_artifact["feature_names"],
                top_n=5,
            )
            risk_factors_out = [RiskFactor(**rf) for rf in risk_factors]
        except Exception as shap_err:
            logger.warning("SHAP analysis failed: %s", str(shap_err))
            risk_factors_out = []

        return PredictionResponse(
            fraud_probability=result["fraud_probability"],
            prediction=result["prediction"],
            confidence_level=result["confidence_level"],
            top_risk_factors=risk_factors_out,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Prediction error: %s", str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    tags=["Model Info"],
    summary="Get information about the trained model",
)
async def model_info():
    """
    Returns metadata about the currently loaded model including
    its name, number of features, training date, and evaluation metrics.
    """
    if not model_artifact:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train the model first using run.py.",
        )

    return ModelInfoResponse(
        model_name=model_artifact.get("model_name", "Unknown"),
        n_features=model_artifact.get("n_features", 0),
        date_trained=model_artifact.get("date_trained", "Unknown"),
        metrics=model_artifact.get("metrics", {}),
    )


# ── Run directly ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
