"""Streamlit app: collects engine sensor inputs into a dataframe and predicts if maintenance is needed."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "best_production_model.joblib"
CLASSIFICATION_THRESHOLD = 0.55

st.set_page_config(page_title="Predictive Maintenance Dashboard", page_icon="🔧", layout="wide")
st.title("Engine Predictive Maintenance - Failure Predictor")
st.write("Enter real-time engine sensor readings below to estimate if the engine needs maintenance.")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error(f"Model file not found at '{MODEL_PATH}'. Please run the training pipeline to generate the production model.")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Engine Speeds & Pressures")
    rpm = st.number_input("Engine rpm", min_value=0, max_value=5000, value=800, step=10)
    lub_oil_press = st.number_input("Lub oil pressure (bar)", min_value=0.0, max_value=10.0, value=3.2, step=0.1)
    fuel_press = st.number_input("Fuel pressure (bar)", min_value=0.0, max_value=30.0, value=6.5, step=0.1)

with col2:
    st.subheader("Temperatures & Coolant")
    coolant_press = st.number_input("Coolant pressure (bar)", min_value=0.0, max_value=10.0, value=2.2, step=0.1)
    lub_oil_temp = st.number_input("lub oil temp (°C)", min_value=0.0, max_value=150.0, value=77.0, step=0.1)
    coolant_temp = st.number_input("Coolant temp (°C)", min_value=0.0, max_value=250.0, value=78.0, step=0.1)

# Create input dataframe with the exact feature names used during training
input_df = pd.DataFrame([{
    "Engine rpm": rpm,
    "Lub oil pressure": lub_oil_press,
    "Fuel pressure": fuel_press,
    "Coolant pressure": coolant_press,
    "lub oil temp": lub_oil_temp,
    "Coolant temp": coolant_temp
}])

st.subheader("Input Sensor Summary")
st.dataframe(input_df, use_container_width=True)

if st.button("Predict Engine Status", type="primary"):
    # Predict probability of needing maintenance (Class 1)
    prob = float(model.predict_proba(input_df)[0, 1])
    
    st.subheader("Analysis Result")
    if prob >= CLASSIFICATION_THRESHOLD:
        st.error(f"🚨 ALERT: Engine needs maintenance! Fault probability is {prob:.1%} (Threshold: {CLASSIFICATION_THRESHOLD:.2f})")
    else:
        st.success(f"✅ OK: Engine operating normally. Fault probability is {prob:.1%} (Threshold: {CLASSIFICATION_THRESHOLD:.2f})")
