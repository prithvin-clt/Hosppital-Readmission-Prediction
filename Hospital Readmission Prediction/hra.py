import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------------------------
# Load saved artifacts
# --------------------------------------------------
model = joblib.load("readmission_rf_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Hospital Readmission Predictor",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 Hospital Readmission Risk Predictor")
st.write(
    "This app predicts the **risk of hospital readmission within 30 days** "
    "using a machine learning model."
)

st.divider()

# --------------------------------------------------
# User Inputs
# --------------------------------------------------
st.subheader("📝 Patient Information")

age = st.number_input("Age", min_value=0, max_value=120, value=60)
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
cholesterol = st.number_input("Cholesterol", min_value=100, max_value=400, value=200)

systolic_bp = st.number_input("Systolic BP", min_value=80, max_value=250, value=120)
diastolic_bp = st.number_input("Diastolic BP", min_value=40, max_value=150, value=80)

length_of_stay = st.slider("Length of Stay (days)", 1, 30, 5)
medication_count = st.slider("Medication Count", 0, 20, 4)

diabetes = st.selectbox("Diabetes", ["No", "Yes"])
hypertension = st.selectbox("Hypertension", ["No", "Yes"])
gender = st.selectbox("Gender", ["Male", "Female"])
discharge = st.selectbox(
    "Discharge Destination",
    ["Home", "Nursing_Facility", "Rehabilitation"]
)

# --------------------------------------------------
# Convert inputs to model format
# --------------------------------------------------
input_dict = {
    "age": age,
    "bmi": bmi,
    "cholesterol": cholesterol,
    "systolic_bp": systolic_bp,
    "diastolic_bp": diastolic_bp,
    "length_of_stay": length_of_stay,
    "medication_count": medication_count,
    "diabetes": 1 if diabetes == "Yes" else 0,
    "hypertension": 1 if hypertension == "Yes" else 0,
    "gender_Male": 1 if gender == "Male" else 0,
    "discharge_destination_Nursing_Facility": 1 if discharge == "Nursing_Facility" else 0,
    "discharge_destination_Rehabilitation": 1 if discharge == "Rehabilitation" else 0
}

# Create dataframe with correct column order
input_df = pd.DataFrame([input_dict])

# Add missing columns (important!)
for col in feature_names:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[feature_names]

# Scale input
input_scaled = scaler.transform(input_df)

# --------------------------------------------------
# Prediction
# --------------------------------------------------
st.divider()

if st.button("🔍 Predict Readmission Risk"):
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.error("⚠️ High Risk of Readmission")
    else:
        st.success("✅ Low Risk of Readmission")

    st.metric(
        label="Readmission Risk Probability",
        value=f"{probability * 100:.2f}%"
    )

    # Risk category
    if probability < 0.3:
        st.info("🟢 Risk Level: Low")
    elif probability < 0.6:
        st.warning("🟡 Risk Level: Medium")
    else:
        st.error("🔴 Risk Level: High")

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.divider()
st.caption("Built with ❤️ using Machine Learning & Streamlit")
