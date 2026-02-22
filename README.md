# LSTM Time-Series Prediction Task

## Problem Statement
Predict stock market trends using historical time-series data. This project implements a memory-based neural network (LSTM) to forecast Apple (AAPL) stock closing prices.

## Dataset
- **Source:** Yahoo Finance (via `yfinance` API)
- **Data:** Daily closing prices for AAPL from 2015 to 2024.

## Model Architecture
- **Type:** Long Short-Term Memory (LSTM) Recurrent Neural Network.
- **Structure:**
  - Input Layer: Sequences of 60 days.
  - Hidden Layer 1: LSTM (50 units) + Dropout (0.2).
  - Hidden Layer 2: LSTM (50 units) + Dropout (0.2).
  - Output Layer: Dense (1 unit).

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt