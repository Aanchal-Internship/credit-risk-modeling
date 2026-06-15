import os
import json
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import xgboost as xgb

# Paths
BASE_DIR = os.path.dirname(__file__)
DATA_SPLITS = os.path.join(BASE_DIR, "data", "splits.npz")
MODEL_DIR = os.path.join(BASE_DIR, "models")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    data = np.load(DATA_SPLITS)
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    return X_train, X_test, y_train, y_test

def apply_smote(X, y):
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X, y)
    return X_res, y_res

def train_logistic(X_train, y_train):
    model = LogisticRegression(max_iter=500, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def train_lightgbm(X_train, y_train):
    model = lgb.LGBMClassifier(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)
    return model

def train_xgboost(X_train, y_train):
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=300, random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probs),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "classification_report": classification_report(y_test, preds, output_dict=True)
    }
    return metrics

def main():
    X_train, X_test, y_train, y_test = load_data()
    # Apply SMOTE
    X_train_bal, y_train_bal = apply_smote(X_train, y_train)

    models = {
        "logistic_regression": train_logistic(X_train_bal, y_train_bal),
        "random_forest": train_random_forest(X_train_bal, y_train_bal),
        "lightgbm": train_lightgbm(X_train_bal, y_train_bal),
        "xgboost": train_xgboost(X_train_bal, y_train_bal)
    }

    all_metrics = {}
    best_score = -1
    best_name = None
    for name, model in models.items():
        metrics = evaluate(model, X_test, y_test)
        all_metrics[name] = metrics
        if metrics["roc_auc"] > best_score:
            best_score = metrics["roc_auc"]
            best_name = name
            # Save the best model
            joblib.dump(model, BEST_MODEL_PATH)

    # Save metrics JSON
    with open(METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"Training completed. Best model: {best_name} (ROC-AUC = {best_score:.4f})")
    print(f"Metrics saved to {METRICS_PATH}")
    print(f"Best model saved to {BEST_MODEL_PATH}")

if __name__ == "__main__":
    main()
