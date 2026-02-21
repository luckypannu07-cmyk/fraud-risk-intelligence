import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from src.feature_engineering import create_features

# Get project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Build path to dataset
data_path = os.path.join(BASE_DIR, "data", "creditcard.csv")

# Load data
df = pd.read_csv(data_path)

# Feature engineering
df = create_features(df)

X = df.drop("Class", axis=1)
y = df["Class"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Handle imbalance
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Model
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=10,
    random_state=42,
    eval_metric="logloss"
)

model.fit(X_train_res, y_train_res)

# Evaluation
y_pred_prob = model.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_pred_prob)

print("ROC-AUC Score:", roc_auc)
print(classification_report(y_test, model.predict(X_test)))

# Save model properly
model_path = os.path.join(BASE_DIR, "models", "xgb_model.pkl")
joblib.dump(model, model_path)

print("Model saved successfully at:", model_path)