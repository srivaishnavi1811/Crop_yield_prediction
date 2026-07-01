import streamlit as st
import pickle
import numpy as np

# Page config setup
st.set_page_config(
    page_title="Crop Yield Predictor",
    page_icon="🌾",
    layout="centered"
)

# Title and description
st.title("🌾 Crop Yield Prediction App")
st.write("Enter the environmental conditions and agricultural management inputs to estimate crop yield.")
st.markdown("---")

# Cached loader to read the ML components efficiently
@st.cache_resource
def load_ml_components():
    with open('lasso_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('scaler.pkl', 'rb') as scaler_file:
        scaler = pickle.load(scaler_file)
    return model, scaler

try:
    lasso_model, scaler = load_ml_components()

    # Split features into 2 visually clean columns
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Environmental Factors")
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=150.0, step=1.0, 
                                   help="Total rainfall received in mm")
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0, step=0.1)
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=60.0, step=1.0)
        wind_speed = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=100.0, value=15.0, step=0.1)

    with col2:
        st.subheader("Agricultural Inputs")
        soil_pH = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1,
                                  help="Acidity or alkalinity level of the soil")
        fertilizer = st.number_input("Fertilizer Amount (kg/ha)", min_value=0.0, max_value=300.0, value=100.0, step=1.0)
        pesticide = st.number_input("Pesticide Amount (kg/ha)", min_value=0.0, max_value=150.0, value=45.0, step=1.0)
        seed_quality = st.slider("Seed Quality Score", min_value=1, max_value=10, value=5, step=1,
                                 help="Rate the quality of seed from 1 (Lowest) to 10 (Highest)")

    st.markdown("---")

    # Prediction Action Trigger
    if st.button("🌾 Calculate Expected Yield", type="primary", use_container_width=True):
        
        # 1. Gather features in the EXACT column sequence required by the training setup:
        # ['Rainfall', 'Temperature', 'Soil_pH', 'Humidity', 'Fertilizer', 'Pesticide', 'Seed_Quality', 'Wind_Speed']
        raw_features = np.array([[rainfall, temperature, soil_pH, humidity, fertilizer, pesticide, seed_quality, wind_speed]])
        
        # 2. Process inputs with the imported scaler 
        scaled_features = scaler.transform(raw_features)
        
        # 3. Request yield estimate from the model
        predicted_yield = lasso_model.predict(scaled_features)[0]
        
        # Prevent any negative yield figures from displaying due to outlier edge-case inputs
        final_yield = max(0.0, predicted_yield)
        
        # 4. Present final result
        st.success(f"### 🎉 Estimated Crop Yield: {final_yield:.2f} units")

except FileNotFoundError:
    st.error("⚠️ **Missing Components:** Make sure both `lasso_model.pkl` and `scaler.pkl` are exported from your notebook and sitting in this exact folder location.")
except Exception as e:
    st.error(f"An unexpected error occurred: {e}")