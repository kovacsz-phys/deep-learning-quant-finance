"""Tests for the neural-network training pipeline."""

import numpy as np
import pytest

from quant_finance.training import train_black_scholes_model


def test_training_pipeline_output_shapes():
    model, scaler, history, X_test, y_test = train_black_scholes_model(
        n_samples=200,
        seed=42,
        epochs=2,
        batch_size=32,
        patience=2,
    )

    assert X_test.shape == (30, 4)
    assert y_test.shape == (30, 1)
    assert scaler.mean_.shape == (4,)
    assert len(history.history["loss"]) >= 1
    assert model.count_params() == 6593


def test_training_predictions_are_finite():
    model, scaler, history, X_test, y_test = train_black_scholes_model(
        n_samples=200,
        seed=42,
        epochs=2,
        batch_size=32,
        patience=2,
    )

    fractions = model.predict(X_test, verbose=0)

    assert fractions.shape == (30, 1)
    assert np.all(np.isfinite(fractions))
    assert np.all(fractions > 0.0)
    assert np.all(fractions < 1.0)
    # Returned test targets remain actual normalized call prices.
    assert np.all(y_test >= 0.0)


def test_training_scaler_is_fitted():
    _, scaler, _, _, _ = train_black_scholes_model(
        n_samples=200,
        seed=42,
        epochs=1,
        batch_size=32,
        patience=1,
    )

    assert scaler.n_features_in_ == 4
    assert np.all(np.isfinite(scaler.mean_))
    assert np.all(np.isfinite(scaler.scale_))
    assert np.all(scaler.scale_ > 0)


@pytest.mark.parametrize(
    ("kwargs", "exception"),
    [
        ({"n_samples": 10}, ValueError),
        ({"n_samples": 100.5}, TypeError),
        ({"seed": 1.5}, TypeError),
        ({"epochs": 0}, ValueError),
        ({"epochs": 1.5}, TypeError),
        ({"batch_size": 0}, ValueError),
        ({"batch_size": 1.5}, TypeError),
        ({"patience": -1}, ValueError),
        ({"patience": 1.5}, TypeError),
    ],
)
def test_training_input_validation(kwargs, exception):
    with pytest.raises(exception):
        train_black_scholes_model(**kwargs)
