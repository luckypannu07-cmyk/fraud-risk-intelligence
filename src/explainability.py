import shap
import joblib
import os
import pandas as pd
from src.feature_engineering import create_features

# Get base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_model():
    model_path = os.path.join(BASE_DIR, "models", "xgb_model.pkl")
    return joblib.load(model_path)

def get_sample_data(n=1000):
    data_path = os.path.join(BASE_DIR, "data", "creditcard.csv")
    df = pd.read_csv(data_path)
    df = create_features(df)
    X = df.drop("Class", axis=1)
    return X.sample(n)

def compute_shap_values():
    model = load_model()
    X_sample = get_sample_data()

    explainer = shap.Explainer(model)
    shap_values = explainer(X_sample)

    return shap_values, X_sample