import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DATA_FILE = os.path.join(DATA_DIR, "german_credit.csv")
SUMMARY_FILE = os.path.join(DATA_DIR, "data_summary.json")

def download_dataset():
    """Download German Credit dataset from Kaggle if not already present.
    Requires Kaggle API token configured.
    """
    if not os.path.exists(DATA_FILE):
        # Ensure data directory exists
        os.makedirs(DATA_DIR, exist_ok=True)
        # Use kaggle CLI to download the dataset
        # Dataset: https://www.kaggle.com/datasets/uciml/german-credit
        os.system(f"kaggle datasets download -d uciml/german-credit -p {DATA_DIR} --unzip")
        # The downloaded file may be named 'GermanCredit.csv' or similar; rename for consistency
        for f in os.listdir(DATA_DIR):
            if f.lower().endswith('.csv') and f.lower() != 'german_credit.csv':
                os.rename(os.path.join(DATA_DIR, f), DATA_FILE)
                break
    return DATA_FILE

def load_data():
    path = download_dataset()
    df = pd.read_csv(path)
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Rename target column to 'default' (1 = good, 2 = bad in original)
    if 'Class' in df.columns:
        df['default'] = df['Class'].apply(lambda x: 1 if x == 2 else 0)  # 1 = default (bad)
        df.drop('Class', axis=1, inplace=True)
    # Example engineered features (based on typical credit fields)
    # Debt-to-Income Ratio: assume 'Credit amount' as debt, 'Duration' as months, and approximate income
    if 'Credit amount' in df.columns and 'Duration' in df.columns:
        # Approximate monthly income as Credit amount / Duration * 0.4 (placeholder)
        df['monthly_income_est'] = df['Credit amount'] / df['Duration'] * 0.4
        df['debt_to_income'] = df['Credit amount'] / (df['monthly_income_est'] * df['Duration'] + 1e-6)
    # Credit Utilization: use Credit amount relative to a static limit (e.g., 20000)
    df['credit_utilization'] = df['Credit amount'] / 20000.0
    # Loan-to-Income Ratio: same as debt_to_income but using duration as factor
    df['loan_to_income'] = df['Credit amount'] / (df['monthly_income_est'] * 12 + 1e-6)
    # Credit History Length: approximate from 'Duration' (months)
    df['credit_history_length'] = df['Duration']
    return df

def preprocess(df: pd.DataFrame):
    df = engineer_features(df)
    # Separate target
    y = df['default']
    X = df.drop('default', axis=1)
    # Identify categorical and numeric columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    # Define preprocessing pipeline
    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ]
    )
    # Fit‑transform
    X_processed = preprocessor.fit_transform(X)
    # Save preprocessing object for later inference
    preprocess_path = os.path.join(os.path.dirname(__file__), "models", "preprocessor.pkl")
    os.makedirs(os.path.dirname(preprocess_path), exist_ok=True)
    import joblib
    joblib.dump(preprocessor, preprocess_path)
    # Save summary stats
    summary = {
        "num_rows": df.shape[0],
        "num_features": X_processed.shape[1],
        "categorical_features": categorical_cols,
        "numeric_features": numeric_cols
    }
    with open(SUMMARY_FILE, "w") as f:
        json.dump(summary, f, indent=2)
    # Split into train/test for downstream training scripts
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess(df)
    # Save splits for training script
    splits_path = os.path.join(os.path.dirname(__file__), "data", "splits.npz")
    np.savez_compressed(splits_path, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
    print(f"Preprocessing complete. Splits saved to {splits_path}")
