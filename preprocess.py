import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

TICKER = 'AAPL'
START_DATE = '2015-01-01'
END_DATE = '2024-01-01'
LOOK_BACK = 60


def get_data():
    df = yf.download(TICKER, start=START_DATE, end=END_DATE)
    data = df[['Close']].values
    return data, df.index


def prepare_data(data):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    joblib.dump(scaler, 'scaler.pkl')

    X, y = [], []
    for i in range(LOOK_BACK, len(scaled_data)):
        X.append(scaled_data[i - LOOK_BACK:i, 0])
        y.append(scaled_data[i, 0])

    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    return X, y, scaler


if __name__ == "__main__":
    raw_data, _ = get_data()
    X, y, _ = prepare_data(raw_data)
    print(f"Data prepared. X shape: {X.shape}, y shape: {y.shape}")