# 🛡️ Real-Time Credit Card Fraud Detection System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-337AB7)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-purple)

A production-grade, end-to-end fraud detection system that uses machine learning to identify fraudulent credit card transactions in real time, with explainable AI (SHAP), a REST API, and an interactive dashboard.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    FRAUD DETECTION SYSTEM                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐    ┌──────────────┐    ┌────────────────┐        │
│  │  Data     │───▶│  Model       │───▶│  Evaluation    │        │
│  │  Module   │    │  Training    │    │  & Selection   │        │
│  └──────────┘    └──────────────┘    └──────┬─────────┘        │
│       │                                      │                  │
│       │          ┌──────────────┐            │                  │
│       └─────────▶│  SHAP        │◀───────────┘                  │
│                  │  Explainer   │                                │
│                  └──────┬───────┘                                │
│                         │                                       │
│              ┌──────────┼──────────┐                            │
│              ▼          ▼          ▼                             │
│  ┌──────────────┐ ┌──────────┐ ┌───────────────┐              │
│  │  FastAPI      │ │ Streamlit│ │  Transaction  │              │
│  │  REST API     │ │ Dashboard│ │  Simulator    │              │
│  │  :8000        │ │  :8501   │ │               │              │
│  └──────────────┘ └──────────┘ └───────────────┘              │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
fraud-detection-system/
├── data/
│   └── load_data.py           # Dataset generation & preprocessing
├── models/
│   ├── train_models.py        # Model training (LR, RF, XGB, IF)
│   ├── evaluate_models.py     # Model evaluation & comparison
│   └── best_model.pkl         # Saved best model (after training)
├── explainability/
│   └── shap_analysis.py       # SHAP explainability & plots
├── simulator/
│   └── transaction_simulator.py  # Fake transaction generator
├── api/
│   ├── main.py                # FastAPI REST API
│   └── schemas.py             # Pydantic request/response models
├── dashboard/
│   └── app.py                 # Streamlit interactive dashboard
├── outputs/
│   └── shap_plots/            # Generated SHAP visualizations
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── run.py                     # Pipeline orchestrator
```

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.9 or higher
- pip package manager

### 2. Install Dependencies

```bash
cd fraud-detection-system
pip install -r requirements.txt
```

### 3. Run the Full Pipeline

```bash
python run.py
```

This will:
1. Generate a simulated fraud dataset (10,000 transactions, ~2% fraud)
2. Preprocess with SMOTE, RandomUnderSampler, and class weights
3. Train 4 models (Logistic Regression, Random Forest, XGBoost, Isolation Forest)
4. Evaluate and select the best model (by recall + ROC-AUC)
5. Generate SHAP explainability plots
6. Simulate 20 transactions and show predictions

### 4. Launch the API

```bash
python run.py --api
# Or directly:
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

API docs available at: http://localhost:8000/docs

### 5. Launch the Dashboard

```bash
python run.py --dashboard
# Or directly:
streamlit run dashboard/app.py --server.port 8501
```

Dashboard available at: http://localhost:8501

---

## 🔌 API Endpoints

### `POST /predict-fraud`

Predict whether a transaction is fraudulent.

**Request:**
```json
{
    "amount": 4500.00,
    "merchant_category": "online_electronics",
    "location": "foreign",
    "hour_of_day": 2,
    "day_of_week": 5,
    "time_since_last_txn": 2.0,
    "avg_daily_spend": 150.00,
    "transaction_count_24h": 1,
    "distance_from_home": 500.0
}
```

**Response:**
```json
{
    "fraud_probability": 0.8734,
    "prediction": "Fraud",
    "confidence_level": "High",
    "top_risk_factors": [
        {"feature": "amount", "contribution": 0.3421, "impact": "increases fraud risk"},
        {"feature": "distance_from_home", "contribution": 0.2156, "impact": "increases fraud risk"},
        {"feature": "is_foreign", "contribution": 0.1893, "impact": "increases fraud risk"}
    ]
}
```

### `GET /model-info`

Get metadata about the deployed model.

**Response:**
```json
{
    "model_name": "XGBoost",
    "n_features": 21,
    "date_trained": "2026-03-10T22:00:00",
    "metrics": {
        "precision": 0.9123,
        "recall": 0.9450,
        "f1_score": 0.9284,
        "roc_auc": 0.9812
    }
}
```

---

## 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| 🔍 **Transaction Monitor** | Enter transaction details, see fraud probability gauge, SHAP risk factors |
| 📊 **Model Performance** | ROC curves, metrics comparison table, confusion matrices |
| 📈 **Analytics** | Fraud rate charts, amount distributions, feature importance |
| ⚡ **Real-Time Feed** | Simulated live transaction stream with auto-flagging |

---

## 🤖 Models

| Model | Strategy |
|-------|----------|
| **Logistic Regression** | Class weights on original scaled data |
| **Random Forest** | Class weights + SMOTE-resampled data |
| **XGBoost** | scale_pos_weight + SMOTE-resampled data |
| **Isolation Forest** | Unsupervised anomaly detection |

Best model is auto-selected by **recall** (primary) and **ROC-AUC** (secondary).

---

## 🧰 Tech Stack

- **ML/Data**: pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn
- **Explainability**: SHAP
- **API**: FastAPI, Uvicorn, Pydantic
- **Dashboard**: Streamlit, Plotly
- **Visualization**: Matplotlib, Seaborn
- **Serialization**: Joblib

---

## 🔮 Future Improvements

- [ ] Integrate real Kaggle dataset or live banking API
- [ ] Add deep learning model (LSTM for sequence-based detection)
- [ ] Implement model retraining pipeline with drift detection
- [ ] Add user authentication to the dashboard
- [ ] Deploy with Docker & Kubernetes
- [ ] Add alerting system (email/Slack for flagged transactions)
- [ ] Connect to a database for transaction logging
- [ ] Add A/B testing framework for model comparison in production

---

## 📸 Screenshots

_Run the dashboard to see the interactive UI with fraud gauges, ROC curves, and real-time feed._

---

## 📄 License

This project is for educational and demonstration purposes.
