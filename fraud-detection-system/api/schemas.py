"""
Pydantic Schemas for FastAPI
==============================
Input validation and response models for the fraud detection API.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    """Input schema for a transaction to predict fraud."""

    amount: float = Field(..., gt=0, description="Transaction amount in dollars")
    merchant_category: str = Field(
        ...,
        description="Merchant category (e.g., grocery, online_electronics, travel)",
    )
    location: str = Field(
        ...,
        description="Transaction location: domestic, foreign, or online",
    )
    hour_of_day: int = Field(..., ge=0, le=23, description="Hour of transaction (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Mon, 6=Sun)")
    time_since_last_txn: float = Field(
        ..., ge=0, description="Hours since last transaction"
    )
    avg_daily_spend: float = Field(..., gt=0, description="Average daily spending in dollars")
    transaction_count_24h: int = Field(
        ..., ge=0, description="Number of transactions in last 24 hours"
    )
    distance_from_home: float = Field(
        ..., ge=0, description="Distance from home in km"
    )
    is_foreign: Optional[int] = Field(
        None, ge=0, le=1, description="Auto-derived from location if not provided"
    )
    is_weekend: Optional[int] = Field(
        None, ge=0, le=1, description="Auto-derived from day_of_week if not provided"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "amount": 4500.00,
                    "merchant_category": "online_electronics",
                    "location": "foreign",
                    "hour_of_day": 2,
                    "day_of_week": 5,
                    "time_since_last_txn": 2.0,
                    "avg_daily_spend": 150.00,
                    "transaction_count_24h": 1,
                    "distance_from_home": 500.0,
                }
            ]
        }
    }


class RiskFactor(BaseModel):
    """A single risk factor from SHAP analysis."""

    feature: str = Field(..., description="Feature name")
    contribution: float = Field(..., description="SHAP contribution value")
    impact: str = Field(..., description="Direction of impact on fraud risk")


class PredictionResponse(BaseModel):
    """Response schema for fraud prediction."""

    fraud_probability: float = Field(
        ..., ge=0, le=1, description="Probability of fraud (0 to 1)"
    )
    prediction: str = Field(..., description="'Fraud' or 'Legitimate'")
    confidence_level: str = Field(..., description="'High', 'Medium', or 'Low'")
    top_risk_factors: List[RiskFactor] = Field(
        default_factory=list, description="Top contributing features from SHAP"
    )


class ModelInfoResponse(BaseModel):
    """Response schema for model info endpoint."""

    model_name: str = Field(..., description="Name of the best model")
    n_features: int = Field(..., description="Number of features used")
    date_trained: str = Field(..., description="ISO datetime of training")
    metrics: dict = Field(default_factory=dict, description="Training evaluation metrics")


class ErrorResponse(BaseModel):
    """Standard error response."""

    detail: str = Field(..., description="Error description")
