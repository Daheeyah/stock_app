import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Load the pre-trained model and scaler
model = load_model("lstm_model.h5")
scaler = joblib.load("scaler.pkl")

st.title("Stock Price Prediction App")

price = st.number_input(
    "Enter Closing Price",
    min_value=0.0
)

if st.button("Predict"):
    scaled = scaler.transform(
        np.array([[price]])
    )

    prediction = model.predict(
        scaled.reshape(1, 1, 1)
    )

    result = scaler.inverse_transform(
        prediction
    )

    st.success(
        f"Predicted Price: ${result[0][0]:.2f}"
    )