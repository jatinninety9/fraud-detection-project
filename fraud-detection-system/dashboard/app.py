"""
Streamlit Dashboard — Fraud Detection System (Simplified)
============================================================
Beginner-friendly 3-page dashboard for fraud detection.
"""

import os
import sys
import json
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.train_models import load_best_model
from simulator.transaction_simulator import (
    generate_single_transaction,
    predict_transaction,
    prepare_transaction_for_model,
)

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
)


# ── Load Model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """Load the trained model (cached)."""
    try:
        model_path = os.path.join(PROJECT_ROOT, "models", "best_model.pkl")
        return load_best_model(model_path)
    except FileNotFoundError:
        return None


@st.cache_data
def load_metrics():
    """Load saved metrics (cached)."""
    metrics_path = os.path.join(PROJECT_ROOT, "models", "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f)
    return None


artifact = load_model()
metrics_data = load_metrics()

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("🛡️ Fraud Detector")
page = st.sidebar.radio(
    "Go to",
    ["🔍 Check Transaction", "📊 Model Results", "⚡ Live Simulation"],
)

if artifact:
    st.sidebar.success(f"Model: {artifact['model_name']}")
else:
    st.sidebar.error("No model found. Run `python run.py` first.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: Check a Transaction
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🔍 Check Transaction":
    st.title("🔍 Check a Transaction")
    st.write("Enter a transaction below to see if it's fraudulent.")

    if not artifact:
        st.error("No model loaded. Run `python run.py` first.")
        st.stop()

    # Simple form
    col1, col2 = st.columns(2)
    with col1:
        amount = st.number_input("💰 Amount ($)", min_value=1.0, max_value=50000.0, value=100.0, step=10.0)
        location = st.selectbox("📍 Location", ["domestic", "foreign", "online"])
        merchant = st.selectbox("🏪 Merchant Type", [
            "grocery", "gas_station", "online_electronics", "restaurant",
            "travel", "entertainment", "healthcare", "clothing", "utilities", "atm"
        ])
    with col2:
        hour = st.slider("🕐 Hour of Day (0-23)", 0, 23, 14)
        distance = st.slider("📏 Distance from Home (km)", 0, 2000, 10)
        txn_count = st.slider("🔢 Transactions today", 0, 20, 3)

    if st.button("🔍 Check for Fraud", type="primary", use_container_width=True):
        # Build transaction
        txn = {
            "amount": amount,
            "merchant_category": merchant,
            "location": location,
            "hour_of_day": hour,
            "day_of_week": datetime.now().weekday(),
            "time_since_last_txn": 5.0,
            "avg_daily_spend": 150.0,
            "transaction_count_24h": txn_count,
            "distance_from_home": distance,
            "is_foreign": 1 if location == "foreign" else 0,
            "is_weekend": 1 if datetime.now().weekday() >= 5 else 0,
        }

        features = prepare_transaction_for_model(
            txn, artifact["feature_names"], artifact["scaler"]
        )
        result = predict_transaction(artifact["model"], features, artifact["model_name"])

        st.divider()

        # Show result
        prob = result["fraud_probability"]
        is_fraud = result["prediction"] == "Fraud"

        # Big result display
        if is_fraud:
            st.error(f"## 🚨 FRAUD DETECTED\n**Fraud Probability: {prob:.0%}**")
        else:
            st.success(f"## ✅ LOOKS SAFE\n**Fraud Probability: {prob:.0%}**")

        # Simple gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#ff4444" if is_fraud else "#44bb44"},
                "steps": [
                    {"range": [0, 30], "color": "#e8f5e9"},
                    {"range": [30, 70], "color": "#fff3e0"},
                    {"range": [70, 100], "color": "#ffebee"},
                ],
            },
        ))
        fig.update_layout(height=250, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

        # Simple explanation
        st.subheader("Why?")
        reasons = []
        if amount > 1000:
            reasons.append(f"💰 High amount: **${amount:,.2f}**")
        if location == "foreign":
            reasons.append("🌍 Transaction from a **foreign** location")
        if hour < 5 or hour > 22:
            reasons.append(f"🌙 Unusual time: **{hour}:00** (late night)")
        if distance > 100:
            reasons.append(f"📏 Far from home: **{distance} km**")
        if txn_count > 8:
            reasons.append(f"🔢 Many transactions today: **{txn_count}**")
        if merchant in ["online_electronics", "atm", "travel"]:
            reasons.append(f"🏪 Higher-risk merchant: **{merchant}**")

        if not reasons:
            st.info("This transaction looks normal — no major risk factors found.")
        else:
            for r in reasons:
                st.markdown(f"- {r}")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: Model Results
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Results":
    st.title("📊 Model Results")
    st.write("How well each model performs at catching fraud.")

    if not metrics_data:
        st.error("No metrics found. Run `python run.py` first.")
        st.stop()

    best = metrics_data.get("best_model", "N/A")
    metrics = metrics_data.get("metrics", {})

    st.success(f"🏆 **Best Model: {best}**")

    # Simple table
    st.subheader("Comparison Table")
    rows = []
    for name, m in metrics.items():
        rows.append({
            "Model": name,
            "Catches Fraud (Recall)": f"{m['recall']:.0%}",
            "Accuracy (Precision)": f"{m['precision']:.0%}",
            "F1-Score": f"{m['f1_score']:.2f}",
            "ROC-AUC": f"{m['roc_auc']:.4f}",
        })
    st.table(pd.DataFrame(rows))

    # Confusion matrices
    st.subheader("Confusion Matrices")
    st.caption("Shows how many transactions each model got right vs wrong.")

    cols = st.columns(min(len(metrics), 4))
    for i, (name, m) in enumerate(metrics.items()):
        cm = m.get("confusion_matrix", [[0, 0], [0, 0]])
        with cols[i % len(cols)]:
            st.markdown(f"**{name}**")
            cm_df = pd.DataFrame(
                cm,
                columns=["Predicted Safe", "Predicted Fraud"],
                index=["Actually Safe", "Actually Fraud"],
            )
            st.dataframe(cm_df, use_container_width=True)

    # Bar chart
    st.subheader("Visual Comparison")
    fig = go.Figure()
    model_names = list(metrics.keys())
    for metric_key, label, color in [
        ("recall", "Catches Fraud (Recall)", "#ff6b6b"),
        ("precision", "Accuracy (Precision)", "#4ecdc4"),
        ("roc_auc", "ROC-AUC", "#667eea"),
    ]:
        fig.add_trace(go.Bar(
            name=label,
            x=model_names,
            y=[metrics[m][metric_key] for m in model_names],
            text=[f"{metrics[m][metric_key]:.2f}" for m in model_names],
            textposition="auto",
            marker_color=color,
        ))
    fig.update_layout(barmode="group", height=400, yaxis_range=[0, 1.1])
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: Live Simulation
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚡ Live Simulation":
    st.title("⚡ Live Transaction Simulation")
    st.write("Simulate a batch of random transactions and see which ones get flagged.")

    if not artifact:
        st.error("No model loaded. Run `python run.py` first.")
        st.stop()

    # Controls
    col1, col2 = st.columns(2)
    with col1:
        count = st.slider("How many transactions?", 5, 50, 15)
    with col2:
        fraud_rate = st.slider("Simulated fraud rate", 0.05, 0.50, 0.15, step=0.05)

    if st.button("⚡ Run Simulation", type="primary", use_container_width=True):
        results = []
        for _ in range(count):
            txn = generate_single_transaction(fraud_probability=fraud_rate)
            features = prepare_transaction_for_model(
                txn, artifact["feature_names"], artifact["scaler"]
            )
            pred = predict_transaction(artifact["model"], features, artifact["model_name"])
            results.append({
                "Amount": f"${txn['amount']:,.2f}",
                "Merchant": txn["merchant_category"],
                "Location": txn["location"],
                "Hour": txn["hour_of_day"],
                "Fraud %": f"{pred['fraud_probability']:.0%}",
                "Result": "🚨 Fraud" if pred["prediction"] == "Fraud" else "✅ Safe",
            })

        df = pd.DataFrame(results)
        st.session_state["sim_results"] = df

    if "sim_results" in st.session_state:
        df = st.session_state["sim_results"]

        # Stats
        fraud_count = df["Result"].str.contains("Fraud").sum()
        total = len(df)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total", total)
        col2.metric("Fraud", fraud_count)
        col3.metric("Safe", total - fraud_count)

        # Table
        st.dataframe(df, use_container_width=True, hide_index=True)
