# ===============================
# Risk Scoring Utilities
# ===============================

import numpy as np

# Normalize Isolation Forest scores
def normalize_anomaly_score(scores):
    scores = -scores  # invert (IsolationForest gives negative for anomalies)
    return (scores - scores.min()) / (scores.max() - scores.min())

# Combine supervised + anomaly scores
def calculate_final_risk(fraud_prob, anomaly_score):
    return 0.6 * fraud_prob + 0.4 * anomaly_score

# Convert numeric risk into label
def risk_level(score):
    if score > 0.7:
        return "High"
    elif score > 0.4:
        return "Medium"
    else:
        return "Low"

# Expected financial loss
def expected_loss(probability, amount):
    return probability * amount