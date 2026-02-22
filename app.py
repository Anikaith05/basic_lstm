import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from train import train_model
from evaluate import evaluate_model
import os

st.title("Time-Series Prediction: LSTM Stock Prices")
st.sidebar.header("Controls")

if st.sidebar.button("Train Model"):
    with st.spinner("Training model..."):
        train_model()
    st.success("Model trained successfully.")

if st.sidebar.button("Evaluate Model"):
    if not os.path.exists('lstm_model.h5'):
        st.error("Train the model first.")
    else:
        with st.spinner("Evaluating..."):
            y_actual, y_pred, mse, rmse, mae = evaluate_model()

            st.header("Metrics")
            col1, col2, col3 = st.columns(3)
            col1.metric("MAE", f"{mae:.2f}")
            col2.metric("RMSE", f"{rmse:.2f}")
            col3.metric("MSE", f"{mse:.2f}")

            st.header("Visualization")
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(y_actual, label='Actual', color='blue')
            ax.plot(y_pred, label='Predicted', color='red')
            ax.legend()
            st.pyplot(fig)