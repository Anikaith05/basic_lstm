import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
from preprocess import get_data, prepare_data


def evaluate_model():
    try:
        model = load_model('lstm_model.h5')
        scaler = joblib.load('scaler.pkl')
    except:
        return None, None, 0, 0, 0

    raw_data, _ = get_data()
    X, y, _ = prepare_data(raw_data)

    split_idx = int(len(X) * 0.8)
    X_test = X[split_idx:]
    y_test = y[split_idx:]

    predictions = model.predict(X_test)
    predictions_actual = scaler.inverse_transform(predictions)
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

    mse = mean_squared_error(y_test_actual, predictions_actual)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_actual, predictions_actual)

    return y_test_actual, predictions_actual, mse, rmse, mae


if __name__ == "__main__":
    evaluate_model()