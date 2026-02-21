import sys
import os

# Add project root to Python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

from src.feature_engineering import create_features
from src.risk_scoring import (
    normalize_anomaly_score,
    calculate_final_risk,
    risk_level,
    expected_loss
)

# ==============================
# Get Project Root Path
# ==============================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ==============================
# Load Models
# ==============================

xgb_model = joblib.load(os.path.join(BASE_DIR, "models", "xgb_model.pkl"))
iso_model = joblib.load(os.path.join(BASE_DIR, "models", "iso_model.pkl"))

# ==============================
# Load & Prepare Data
# ==============================

df = pd.read_csv(os.path.join(BASE_DIR, "data", "creditcard.csv"))

# VERY IMPORTANT → apply same feature engineering used in training
df = create_features(df)

X = df.drop("Class", axis=1)

# ==============================
# Compute Model Outputs
# ==============================

fraud_probs = xgb_model.predict_proba(X)[:, 1]

anomaly_raw = iso_model.decision_function(X)
anomaly_scores = normalize_anomaly_score(anomaly_raw)

final_risk = calculate_final_risk(fraud_probs, anomaly_scores)

df["Fraud_Probability"] = fraud_probs
df["Anomaly_Score"] = anomaly_scores
df["Final_Risk"] = final_risk
df["Risk_Level"] = df["Final_Risk"].apply(risk_level)
df["Expected_Loss"] = expected_loss(fraud_probs, df["Amount"])

# ==============================
# Streamlit UI
# ==============================

st.title("🏦 Enterprise Fraud Risk Intelligence Platform")

st.markdown("""
This dashboard combines:
- Supervised ML (XGBoost)
- Anomaly Detection (Isolation Forest)
- Hybrid Risk Scoring
- Explainable AI (SHAP)
- Business Impact Modeling
""")

# ==============================
# KPI Section
# ==============================

col1, col2, col3 = st.columns(3)

col1.metric("Fraud Rate (%)", round(df["Class"].mean() * 100, 3))
col2.metric("High Risk Transactions", (df["Risk_Level"] == "High").sum())
col3.metric("Total Expected Loss ($)", round(df["Expected_Loss"].sum(), 2))

st.divider()

# ==============================
# Risk Distribution
# ==============================

st.subheader("Risk Level Distribution")
st.bar_chart(df["Risk_Level"].value_counts())

st.divider()

# ==============================
# SHAP Explainability
# ==============================

st.subheader("🔍 Transaction-Level Explainability")

explainer = shap.TreeExplainer(xgb_model)

transaction_index = st.number_input(
    "Select Transaction Index",
    min_value=0,
    max_value=len(X) - 1,
    value=0
)

selected_row = X.iloc[[transaction_index]]

shap_values_single = explainer.shap_values(selected_row)

fig, ax = plt.subplots()

shap.waterfall_plot(
    shap.Explanation(
        values=shap_values_single[0],
        base_values=explainer.expected_value,
        data=selected_row.iloc[0],
        feature_names=selected_row.columns
    ),
    show=False
)

st.pyplot(fig)
plt.clf()

# ==============================
# Business Impact Simulation
# ==============================

st.divider()
st.subheader("💼 Business Impact Simulation")

daily_transactions = st.number_input("Daily Transaction Volume", value=500000)
avg_loss = st.number_input("Average Fraud Loss ($)", value=120)

estimated_annual_loss = (
    df["Fraud_Probability"].mean() * daily_transactions * avg_loss * 365
)

st.metric("Estimated Annual Fraud Exposure ($)",
          round(estimated_annual_loss, 2))