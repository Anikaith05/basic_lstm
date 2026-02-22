import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
from preprocess import get_data, prepare_data

EPOCHS = 20
BATCH_SIZE = 32


def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model


def train_model():
    raw_data, _ = get_data()
    X, y, _ = prepare_data(raw_data)

    split_idx = int(len(X) * 0.8)
    X_train, y_train = X[:split_idx], y[:split_idx]

    model = build_model((X_train.shape[1], 1))
    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE)
    model.save('lstm_model.h5')
    print("Model saved as lstm_model.h5")


if __name__ == "__main__":
    train_model()