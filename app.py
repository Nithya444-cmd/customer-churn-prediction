import streamlit as st
import pandas as pd
import pickle

# Load model once
@st.cache_resource
def load_model():
    with open("models/churn_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# Set title
st.title("📊 Customer Churn Prediction App")

# Sidebar form for user input
with st.sidebar.form(key="user_form"):
    st.subheader("📋 Enter Customer Details")

    gender = st.selectbox("Gender", ["Male", "Female"])
    seniorcitizen = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phoneservice = st.selectbox("Phone Service", ["Yes", "No"])
    multiplelines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internetservice = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    onlinesecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    onlinebackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    deviceprotection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    techsupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streamingtv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streamingmovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperlessbilling = st.selectbox("Paperless Billing", ["Yes", "No"])
    paymentmethod = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthlycharges = st.slider("Monthly Charges", 0.0, 150.0, 70.0)
    totalcharges = st.slider("Total Charges", 0.0, 10000.0, 2500.0)

    submit_button = st.form_submit_button(label="Predict Churn")

# Process and predict
if submit_button:
    input_data = {
        'gender': gender,
        'seniorcitizen': seniorcitizen,
        'partner': partner,
        'dependents': dependents,
        'tenure': tenure,
        'phoneservice': phoneservice,
        'multiplelines': multiplelines,
        'internetservice': internetservice,
        'onlinesecurity': onlinesecurity,
        'onlinebackup': onlinebackup,
        'deviceprotection': deviceprotection,
        'techsupport': techsupport,
        'streamingtv': streamingtv,
        'streamingmovies': streamingmovies,
        'contract': contract,
        'paperlessbilling': paperlessbilling,
        'paymentmethod': paymentmethod,
        'monthlycharges': monthlycharges,
        'totalcharges': totalcharges
    }

    input_df = pd.DataFrame([input_data])

    # One-hot encode input
    input_encoded = pd.get_dummies(input_df)

    # Align with training data columns
    for col in model.feature_names_in_:
        if col not in input_encoded.columns:
            input_encoded[col] = 0

    input_encoded = input_encoded[model.feature_names_in_]

    prediction = model.predict(input_encoded)[0]

    if prediction == 1:
        st.error("❌ This customer is likely to churn.")
    else:
        st.success("✅ This customer is not likely to churn.")
