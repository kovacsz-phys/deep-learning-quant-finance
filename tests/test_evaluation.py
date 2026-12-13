"""Tests for bounded-fraction option-pricing evaluation."""

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from quant_finance.black_scholes import black_scholes_call
from quant_finance.evaluation import evaluate_black_scholes_model


class FixedPredictionModel:
    def __init__(self, value):
        self.value = value

    def predict(self, X, verbose=0):
        return np.full((len(X), 1), self.value, dtype=float)


class WrongShapeModel:
    def predict(self, X, verbose=0):
        return np.zeros(len(X), dtype=float)


class NonFiniteModel:
    def predict(self, X, verbose=0):
        return np.full((len(X), 1), np.nan)


@pytest.fixture
def test_data():
    X_raw = np.array(
        [
            [-0.50, 1.0, 0.05, 0.20],
            [-0.10, 2.0, 0.03, 0.25],
            [0.00, 1.0, 0.05, 0.20],
            [0.30, 3.0, 0.02, 0.30],
            [0.60, 0.5, 0.04, 0.40],
        ],
        dtype=np.float32,
    )
    scaler = StandardScaler().fit(X_raw)
    X_scaled = scaler.transform(X_raw).astype(np.float32)

    spot = np.exp(X_raw[:, 0])
    y = black_scholes_call(
        S=spot,
        K=1.0,
        T=X_raw[:, 1],
        r=X_raw[:, 2],
        sigma=X_raw[:, 3],
    ).reshape(-1, 1).astype(np.float32)

    return scaler, X_scaled, y


def _bounds(scaler, X_test):
    raw = scaler.inverse_transform(X_test)
    spot = np.exp(raw[:, 0]).reshape(-1, 1)
    lower = np.maximum(
        spot - np.exp(-raw[:, 2:3] * raw[:, 1:2]), 0.0
    )
    return lower, spot


def _fractions_for_prices(scaler, X_test, prices):
    lower, upper = _bounds(scaler, X_test)
    return (prices - lower) / (upper - lower)


def test_evaluation_metrics_and_moneyness_groups(test_data):
    scaler, X_test, y_test = test_data
    metrics = evaluate_black_scholes_model(
        FixedPredictionModel(0.5), scaler, X_test, y_test
    )

    expected_keys = {
        "mse", "rmse", "mae", "max_absolute_error",
        "mean_actual_price", "mean_predicted_price",
        "minimum_prediction", "maximum_prediction",
        "analytical_max_difference", "negative_predictions",
        "lower_bound_violations", "upper_bound_violations",
        "maximum_lower_bound_violation",
        "maximum_upper_bound_violation", "moneyness_groups",
    }
    assert set(metrics) == expected_keys
    assert metrics["mse"] >= 0.0
    assert metrics["rmse"] >= 0.0
    assert metrics["mae"] >= 0.0
    assert metrics["lower_bound_violations"] == 0
    assert metrics["upper_bound_violations"] == 0
    assert metrics["negative_predictions"] == 0

    groups = metrics["moneyness_groups"]
    assert groups["deep_out_of_money"]["count"] == 1
    assert groups["near_at_money"]["count"] == 2
    assert groups["deep_in_money"]["count"] == 2
    assert sum(group["count"] for group in groups.values()) == len(X_test)


def test_analytical_black_scholes_predictions_have_small_error(test_data):
    scaler, X_test, y_test = test_data
    fractions = _fractions_for_prices(scaler, X_test, y_test)

    class AnalyticalFractionModel:
        def predict(self, X, verbose=0):
            return fractions

    metrics = evaluate_black_scholes_model(
        AnalyticalFractionModel(), scaler, X_test, y_test
    )
    assert metrics["mse"] == pytest.approx(0.0, abs=1e-14)
    assert metrics["mae"] < 1e-7
    assert metrics["analytical_max_difference"] < 1e-7
    assert metrics["lower_bound_violations"] == 0
    assert metrics["upper_bound_violations"] == 0


def test_fraction_below_zero_violates_lower_bound(test_data):
    scaler, X_test, y_test = test_data
    metrics = evaluate_black_scholes_model(
        FixedPredictionModel(-0.1), scaler, X_test, y_test
    )
    assert metrics["lower_bound_violations"] == len(X_test)
    assert metrics["upper_bound_violations"] == 0
    assert metrics["maximum_lower_bound_violation"] > 0.0


def test_fraction_above_one_violates_upper_bound(test_data):
    scaler, X_test, y_test = test_data
    metrics = evaluate_black_scholes_model(
        FixedPredictionModel(1.1), scaler, X_test, y_test
    )
    assert metrics["upper_bound_violations"] == len(X_test)
    assert metrics["maximum_upper_bound_violation"] > 0.0


def test_rejects_invalid_feature_shape(test_data):
    scaler, X_test, y_test = test_data
    with pytest.raises(ValueError, match="X_test must have shape"):
        evaluate_black_scholes_model(
            FixedPredictionModel(0.5), scaler, X_test[:, :3], y_test
        )


def test_rejects_empty_test_dataset(test_data):
    scaler, _, _ = test_data
    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate_black_scholes_model(
            FixedPredictionModel(0.5), scaler,
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
        )


def test_rejects_mismatched_target_shape(test_data):
    scaler, X_test, y_test = test_data
    with pytest.raises(ValueError, match="y_test must have shape"):
        evaluate_black_scholes_model(
            FixedPredictionModel(0.5), scaler, X_test, y_test.ravel()
        )


def test_rejects_non_finite_test_data(test_data):
    scaler, X_test, y_test = test_data
    invalid_X = X_test.copy()
    invalid_X[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite values"):
        evaluate_black_scholes_model(
            FixedPredictionModel(0.5), scaler, invalid_X, y_test
        )


def test_rejects_wrong_prediction_shape(test_data):
    scaler, X_test, y_test = test_data
    with pytest.raises(ValueError, match="Model predictions must have shape"):
        evaluate_black_scholes_model(
            WrongShapeModel(), scaler, X_test, y_test
        )


def test_rejects_non_finite_predictions(test_data):
    scaler, X_test, y_test = test_data
    with pytest.raises(ValueError, match="finite values"):
        evaluate_black_scholes_model(
            NonFiniteModel(), scaler, X_test, y_test
        )
