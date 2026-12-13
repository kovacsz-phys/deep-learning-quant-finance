"""Training utilities for neural-network option pricing."""

import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from quant_finance.models import create_black_scholes_model
from quant_finance.data_generation import generate_option_dataset


def _call_price_fraction(X: np.ndarray, prices: np.ndarray) -> np.ndarray:
    """Transform normalized call prices into fractions of their bounds."""

    spot = np.exp(X[:, 0])
    maturity = X[:, 1]
    rate = X[:, 2]

    lower = np.maximum(spot - np.exp(-rate * maturity), 0.0)
    upper = spot
    width = upper - lower

    if not np.all(np.isfinite(width)) or np.any(width <= 0.0):
        raise ValueError("Call-price bounds must have a finite positive width.")

    fraction = (prices.reshape(-1) - lower) / width

    # Protect against floating-point prices numerically equal to a bound.
    fraction = np.clip(fraction, 1e-6, 1.0 - 1e-6)
    return fraction.reshape(-1, 1).astype(np.float32)


def train_black_scholes_model(
    n_samples: int = 100_000,
    seed: int = 42,
    epochs: int = 200,
    batch_size: int = 512,
    patience: int = 15,
):
    """Train a network to predict the fraction of the call-price bounds.

    The returned y_test contains actual normalized call prices, not
    transformed training labels.
    """

    if not isinstance(n_samples, (int, np.integer)) or isinstance(
        n_samples, (bool, np.bool_)
    ):
        raise TypeError("n_samples must be an integer.")
    if n_samples < 20:
        raise ValueError("n_samples must be at least 20.")
    if not isinstance(seed, (int, np.integer)) or isinstance(
        seed, (bool, np.bool_)
    ):
        raise TypeError("seed must be an integer.")
    if not isinstance(epochs, int) or isinstance(epochs, bool):
        raise TypeError("epochs must be an integer.")
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool):
        raise TypeError("batch_size must be an integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if not isinstance(patience, int) or isinstance(patience, bool):
        raise TypeError("patience must be an integer.")
    if patience < 0:
        raise ValueError("patience cannot be negative.")

    seed = int(seed)
    tf.keras.utils.set_random_seed(seed)

    X, y = generate_option_dataset(n_samples=n_samples, seed=seed)

    # Split raw features before scaling because the bounds use raw inputs.
    X_train_raw, X_temp_raw, y_train_raw, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=seed
    )
    X_val_raw, X_test_raw, y_val_raw, y_test = train_test_split(
        X_temp_raw, y_temp, test_size=0.50, random_state=seed
    )

    # The network learns the relative position between the two bounds.
    y_train = _call_price_fraction(X_train_raw, y_train_raw)
    y_val = _call_price_fraction(X_val_raw, y_val_raw)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    model = create_black_scholes_model()

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=[early_stopping],
        verbose=2,
    )

    return model, scaler, history, X_test, y_test
