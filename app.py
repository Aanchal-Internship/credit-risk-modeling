import streamlit as st
import pandas as pd
import os
import json
import plotly.express as px
import joblib
import numpy as np
from pathlib import Path

# Load custom CSS
def load_css():
    css_path = Path(__file__).parent / "assets" / "style.css"
    if css_path.exists():
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
SUMMARY_PATH = DATA_DIR / "data_summary.json"

# Helper to load dataset (download if needed via preprocess script)
@st.cache_data
def load_dataset():
    # The preprocess script already downloaded the CSV to data/german_credit.csv
    csv_path = DATA_DIR / "german_credit.csv"
    if not csv_path.exists():
        # Run preprocess to ensure data exists
        preprocess_path = BASE_DIR / "preprocess.py"
        os.system(f"python {preprocess_path}")
    return pd.read_csv(csv_path)

@st.cache_data
def load_summary():
    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH) as f:
            return json.load(f)
    return {}

# Load best model and preprocessor for prediction
@st.cache_resource
def load_model_and_preprocessor():
    model_path = MODEL_DIR / "best_model.pkl"
    preproc_path = MODEL_DIR / "preprocessor.pkl"
    if model_path.exists() and preproc_path.exists():
        model = joblib.load(model_path)
        preprocessor = joblib.load(preproc_path)
        return model, preprocessor
    else:
        st.warning("Trained model not found. Please run Model Training page first.")
        return None, None

# Page: Home
def page_home():
    st.title("Credit Risk Assessment & Loan Default Prediction")
    st.markdown("""
    **Purpose**: Predict the probability of loan default using state‑of‑the‑art machine‑learning models.

    **Business Impact**: Helps banks make data‑driven lending decisions, reduce default losses, and improve portfolio quality.
    """)
    summary = load_summary()
    if summary:
        st.subheader("Dataset Summary")
        st.json(summary)
    else:
        st.info("Dataset summary not available yet. Run the Data Analysis page after preprocessing.")

# Page: Data Analysis
def page_data_analysis():
    st.title("Data Analysis")
    df = load_dataset()
    st.write("First few rows of the dataset:")
    st.dataframe(df.head())
    # Distribution of target
    if 'Class' in df.columns:
        fig = px.histogram(df, x='Class', nbins=2, title='Loan Default Distribution')
        st.plotly_chart(fig, use_container_width=True)
    # Correlation heatmap
    numeric_df = df.select_dtypes(include='number')
    if not numeric_df.empty:
        corr = numeric_df.corr()
        fig = px.imshow(corr, text_auto=True, title='Correlation Heatmap')
        st.plotly_chart(fig, use_container_width=True)
    # Income vs Default (placeholder)
    if 'Credit amount' in df.columns and 'Class' in df.columns:
        fig = px.box(df, x='Class', y='Credit amount', points='all', title='Credit Amount by Default Status')
        st.plotly_chart(fig, use_container_width=True)

# Page: Model Training
def page_model_training():
    st.title("Model Training")
    st.markdown("Click the button below to train all models. This may take a few minutes.")
    if st.button("Train Models"):
        with st.spinner("Training models…"):
            train_path = BASE_DIR / "train_model.py"
            # Run the training script
            result = os.system(f"python {train_path}")
        if result == 0:
            st.success("Training completed! Metrics saved to `models/metrics.json`.")
            # Load and display metrics
            metrics_path = MODEL_DIR / "metrics.json"
            if metrics_path.exists():
                with open(metrics_path) as f:
                    metrics = json.load(f)
                st.subheader("Model Comparison (ROC‑AUC)")
                # Create a simple table
                rows = []
                for name, vals in metrics.items():
                    rows.append({"Model": name, "ROC‑AUC": vals.get('roc_auc')})
                st.table(rows)
        else:
            st.error("Training script failed. Check console output.")

# Page: Risk Prediction
def page_risk_prediction():
    st.title("Risk Prediction")
    model, preprocessor = load_model_and_preprocessor()
    if model is None:
        return
    st.subheader("Enter applicant details")
    # Simple input fields – adjust based on dataset columns
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    income = st.number_input("Annual Income (USD)", min_value=1000, max_value=500000, value=50000)
    credit_score = st.slider("Credit Score (300‑850)", 300, 850, 650)
    credit_amount = st.number_input("Requested Loan Amount", min_value=1000, max_value=200000, value=10000)
    duration = st.selectbox("Loan Duration (months)", options=[12, 24, 36, 48, 60], index=1)
    # Build a DataFrame matching original feature set (using placeholder columns)
    input_dict = {
        "Age": age,
        "Credit amount": credit_amount,
        "Duration": duration,
        "Creditability": 1,  # placeholder dummy column if required
        "Credit score": credit_score,
        "Annual Income": income,
        # Additional engineered features will be computed by the preprocessor pipeline
    }
    # Convert to DataFrame and align column order with original preprocessing expectations
    input_df = pd.DataFrame([input_dict])
    # Apply same preprocessing steps
    X_processed = preprocessor.transform(input_df)
    prob = model.predict_proba(X_processed)[0][1]
    st.metric(label="Default Probability (%)", value=f"{prob*100:.2f}%")
    # Risk tier logic
    if prob < 0.33:
        tier = "Low Risk"
        recommendation = "Approve Loan"
    elif prob < 0.66:
        tier = "Medium Risk"
        recommendation = "Review Manually"
    else:
        tier = "High Risk"
        recommendation = "Reject Loan"
    st.success(f"**Risk Tier:** {tier}")
    st.info(f"**Recommendation:** {recommendation}")

# Page: Explainability
def page_explainability():
    st.title("Explainability (SHAP)")
    model, preprocessor = load_model_and_preprocessor()
    if model is None:
        return
    import shap
    # Load a sample of training data for background
    splits_path = BASE_DIR / "data" / "splits.npz"
    if not splits_path.exists():
        st.warning("Data splits not found. Run preprocessing first.")
        return
    data = np.load(splits_path)
    X_train = data["X_train"]
    # Use KernelExplainer for any model type
    explainer = shap.KernelExplainer(model.predict_proba, X_train[:100])
    st.subheader("Enter applicant details for local explanation")
    # Reuse same input fields as risk prediction
    age = st.number_input("Age", min_value=18, max_value=100, value=30, key="shap_age")
    income = st.number_input("Annual Income (USD)", min_value=1000, max_value=500000, value=50000, key="shap_income")
    credit_score = st.slider("Credit Score (300‑850)", 300, 850, 650, key="shap_score")
    credit_amount = st.number_input("Requested Loan Amount", min_value=1000, max_value=200000, value=10000, key="shap_amount")
    duration = st.selectbox("Loan Duration (months)", options=[12,24,36,48,60], index=1, key="shap_duration")
    input_dict = {
        "Age": age,
        "Credit amount": credit_amount,
        "Duration": duration,
        "Creditability": 1,
        "Credit score": credit_score,
        "Annual Income": income,
    }
    input_df = pd.DataFrame([input_dict])
    X_processed = preprocessor.transform(input_df)
    shap_values = explainer.shap_values(X_processed)
    # Global summary plot (first 200 samples)
    shap.summary_plot(shap_values, X_processed, show=False)
    st.pyplot(bbox_inches='tight')
    # Local force plot
    shap.force_plot(explainer.expected_value[1], shap_values[1], X_processed, matplotlib=True, show=False)
    st.pyplot(bbox_inches='tight')

# Page: Bonus Simulator (placeholder)
def page_bonus_simulator():
    st.title("Bonus: Batch Simulator & Report")
    st.info("Feature under development – upload CSV of applicants to get batch predictions and PDF reports.")

# Main navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Data Analysis", "Model Training", "Risk Prediction", "Explainability", "Bonus Simulator"])

if page == "Home":
    page_home()
elif page == "Data Analysis":
    page_data_analysis()
elif page == "Model Training":
    page_model_training()
elif page == "Risk Prediction":
    page_risk_prediction()
elif page == "Explainability":
    page_explainability()
elif page == "Bonus Simulator":
    page_bonus_simulator()
