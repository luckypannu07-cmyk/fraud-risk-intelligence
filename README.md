
# Enterprise Fraud Risk Intelligence Platform

An end-to-end Machine Learning system for fraud detection combining:

- Supervised Learning (XGBoost)
- Anomaly Detection (Isolation Forest)
- Hybrid Risk Scoring Engine
- Explainable AI (SHAP)
- Business Impact Simulation
- Interactive Streamlit Dashboard

---

## Project Overview

This project simulates an enterprise-grade fraud detection platform used in:

- Audit Analytics
- Risk Advisory
- Financial Consulting
- Regulatory & Compliance Environments

It integrates supervised and unsupervised learning techniques with explainable AI for transparent decision-making.

---

## Architecture

Raw Data  
→ Feature Engineering  
→ Supervised Model (XGBoost)  
→ Anomaly Detection (Isolation Forest)  
→ Hybrid Risk Scoring  
→ SHAP Explainability Layer  
→ Executive Streamlit Dashboard  

---

## Technologies Used

- Python
- Pandas & NumPy
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Matplotlib
- Joblib

---

## Project Structure

fraud-risk-intelligence/
│
├── app/                  # Streamlit dashboard
├── src/                  # ML modules & utilities
│   ├── feature_engineering.py
│   ├── model_supervised.py
│   ├── model_anomaly.py
│   ├── risk_scoring.py
│   ├── explainability.py
│
├── data/                 # Dataset (not included)
├── models/               # Trained models (generated locally)
├── requirements.txt


---

## Dataset

The dataset is not included due to size and licensing.

Download from:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

After downloading, place:

data/creditcard.csv

---

## Installation & Setup

### Clone Repository

git clone https://github.com/YOUR_USERNAME/fraud-risk-intelligence.git  
cd fraud-risk-intelligence

---

### Create Virtual Environment

Windows:

python -m venv venv  
venv\Scripts\activate  

Mac/Linux:

python3 -m venv venv  
source venv/bin/activate  

---

### Install Dependencies

pip install -r requirements.txt

---

## Train Models

python -m src.model_supervised  
python -m src.model_anomaly  

This generates:

models/xgb_model.pkl  
models/iso_model.pkl  

---

## Run Dashboard

streamlit run app/dashboard.py  

Open in browser:
http://localhost:8501

---

## Key Features

- Fraud probability prediction
- Behavioral anomaly scoring
- Hybrid risk score calculation
- Risk level classification (Low / Medium / High)
- Expected financial loss estimation
- Transaction-level SHAP explanation
- Executive KPI dashboard

---

## Business Value

This system demonstrates:

- End-to-end ML pipeline design
- Risk-based decision modeling
- Explainable AI integration
- Enterprise-ready architecture
- Reproducible model training

---

## Target Applications

- UK Financial Services
- US Risk Analytics
- Middle East Digital Transformation
- Big Four Consulting Firms

---

## Future Improvements

- Real-time API deployment (FastAPI)
- Model monitoring & drift detection
- Fairness & bias evaluation
- Docker containerization
- Cloud deployment

---

## Author

Lucky Panu  
Machine Learning | Risk Analytics | Audit Intelligence
