import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"

def load_model():
    """Load the best trained model and the preprocessing pipeline.
    Returns:
        model: Trained classifier with predict and predict_proba methods.
        preprocessor: sklearn ColumnTransformer used for data transformation.
    """
    model_path = MODEL_DIR / "best_model.pkl"
    preproc_path = MODEL_DIR / "preprocessor.pkl"
    if not model_path.exists() or not preproc_path.exists():
        raise FileNotFoundError("Trained model or preprocessor not found. Run training first.")
    model = joblib.load(model_path)
    preprocessor = joblib.load(preproc_path)
    return model, preprocessor

def predict(applicant_dict):
    """Predict default probability for a single applicant.
    Args:
        applicant_dict (dict): Keys correspond to original feature names used in preprocessing.
    Returns:
        prob (float): Probability of default (class 1).
        prediction (int): Predicted class label (0 or 1).
    """
    model, preprocessor = load_model()
    # Convert dict to DataFrame
    df = pd.DataFrame([applicant_dict])
    # Apply same preprocessing pipeline
    X_processed = preprocessor.transform(df)
    prob = model.predict_proba(X_processed)[0][1]
    pred = model.predict(X_processed)[0]
    return prob, pred

if __name__ == "__main__":
    # Simple CLI demo
    import json, sys
    if len(sys.argv) != 2:
        print("Usage: python risk_predictor.py '<json_dict>'")
        sys.exit(1)
    input_dict = json.loads(sys.argv[1])
    prob, pred = predict(input_dict)
    print(f"Default probability: {prob:.4f}, Predicted class: {pred}")
