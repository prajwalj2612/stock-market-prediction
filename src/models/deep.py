from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

try:
    from tensorflow import keras
    from tensorflow.keras import layers
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False

from sklearn.preprocessing import MinMaxScaler
from utils.features import make_sequences
from evaluation.metrics import all_metrics


def _build_lstm(input_shape: Tuple[int, int], units: int = 64, dropout: float = 0.2) -> "keras.Model":
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(units, return_sequences=False),
        layers.Dropout(dropout),
        layers.Dense(1)
    ])
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
    return model


def _build_gru(input_shape: Tuple[int, int], units: int = 64, dropout: float = 0.2) -> "keras.Model":
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.GRU(units, return_sequences=False),
        layers.Dropout(dropout),
        layers.Dense(1)
    ])
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
    return model


def train_deep(df: pd.DataFrame, model_type: str = "LSTM", target: str = "Close",
               window_size: int = 30, test_size: float = 0.2,
               epochs: int = 10, batch_size: int = 32, units: int = 64, dropout: float = 0.2,
               scale_range: tuple[float, float] = (0, 1)) -> Dict[str, Any]:
    if not TENSORFLOW_AVAILABLE:
        raise RuntimeError("TensorFlow is not installed. Install it to use LSTM/GRU models.")

    series = df[target].astype(float).values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=scale_range)

    n = len(series)
    n_test = max(1, int(n * test_size))

    train_series = series[:-n_test]
    test_series = series[-n_test - window_size:]  # include window overlap for sequences

    train_scaled = scaler.fit_transform(train_series)
    test_scaled = scaler.transform(test_series)

    X_train, y_train = make_sequences(train_scaled, window_size)
    X_test, y_test = make_sequences(test_scaled, window_size)

    input_shape = (X_train.shape[1], X_train.shape[2])

    if model_type.upper() == "LSTM":
        model = _build_lstm(input_shape, units=units, dropout=dropout)
    elif model_type.upper() == "GRU":
        model = _build_gru(input_shape, units=units, dropout=dropout)
    else:
        raise ValueError("model_type must be 'LSTM' or 'GRU'")

    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

    y_pred_scaled = model.predict(X_test, verbose=0)
    y_pred = scaler.inverse_transform(y_pred_scaled)
    y_test_inv = scaler.inverse_transform(y_test)

    y_pred = y_pred.reshape(-1)
    y_test_inv = y_test_inv.reshape(-1)

    # Test index aligns to the last n_test points of the original df
    test_index = df.index[-len(y_test_inv):]

    metrics = all_metrics(y_test_inv, y_pred)

    return {
        "model": model,
        "scaler": scaler,
        "y_test": y_test_inv,
        "y_pred": y_pred,
        "metrics": metrics,
        "test_index": test_index,
        "window_size": window_size,
    }
