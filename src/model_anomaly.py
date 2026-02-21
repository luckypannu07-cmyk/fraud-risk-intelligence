import os
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from src.feature_engineering import create_features

# Get project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Build correct path to data
data_path = os.path.join(BASE_DIR, "data", "creditcard.csv")

# Load data
df = pd.read_csv(data_path)
df = create_features(df)

X = df.drop("Class", axis=1)

# Train Isolation Forest
iso_model = IsolationForest(
    n_estimators=200,
    contamination=0.002,
    random_state=42
)

iso_model.fit(X)

# Save model
model_path = os.path.join(BASE_DIR, "models", "iso_model.pkl")
joblib.dump(iso_model, model_path)

print("Isolation Forest trained successfully.")