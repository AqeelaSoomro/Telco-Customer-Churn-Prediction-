import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Load trained model and tools
# -----------------------------
model = joblib.load("best_churn_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📉",
    layout="wide"
)

# -----------------------------
# Title Section
# -----------------------------
st.markdown(
    """
    <h1 style='text-align: center; color: #4CAF50;'>
        📊 Telco Customer Churn Prediction App
    </h1>
    <p style='text-align: center;'>
        Predict whether a customer is likely to churn using Machine Learning
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("🔧 Customer Information")

def user_input():
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    SeniorCitizen = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
    Partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
    Dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])
    tenure = st.sidebar.slider("Tenure (Months)", 0, 72, 12)

    PhoneService = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
    MultipleLines = st.sidebar.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

    InternetService = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    OnlineSecurity = st.sidebar.selectbox("Online Security", ["Yes", "No", "No internet service"])
    OnlineBackup = st.sidebar.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    DeviceProtection = st.sidebar.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    TechSupport = st.sidebar.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    StreamingTV = st.sidebar.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    StreamingMovies = st.sidebar.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    Contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    PaperlessBilling = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
    PaymentMethod = st.sidebar.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )

    MonthlyCharges = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)
    TotalCharges = st.sidebar.slider("Total Charges ($)", 0.0, 9000.0, 2000.0)

    data = {
        "gender": gender,
        "SeniorCitizen": 1 if SeniorCitizen == "Yes" else 0,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }

    return pd.DataFrame([data])

input_df = user_input()

# -----------------------------
# Encode Inputs
# -----------------------------
for col, encoder in label_encoders.items():
    if col in input_df.columns:
        input_df[col] = encoder.transform(input_df[col])

# -----------------------------
# Scale Inputs
# -----------------------------
input_scaled = scaler.transform(input_df)

# -----------------------------
# Prediction
# -----------------------------
prediction = model.predict(input_scaled)[0]
probability = model.predict_proba(input_scaled)[0][1]

# -----------------------------
# Output Section
# -----------------------------
st.subheader("📌 Prediction Result")

col1, col2 = st.columns(2)

with col1:
    if prediction == 1:
        st.error("⚠️ Customer is likely to CHURN")
    else:
        st.success("✅ Customer is likely to STAY")

with col2:
    st.metric("Churn Probability", f"{probability*100:.2f}%")

st.progress(int(probability * 100))

# -----------------------------
# Footer
# -----------------------------
st.markdown(
    """
    <hr>
    <p style='text-align: center; color: gray;'>
        Built with ❤️ using Streamlit & Machine Learning
    </p>
    """,
    unsafe_allow_html=True
)
