"""Evaluation and financial diagnostics for option-pricing models."""

import numpy as np

from quant_finance.black_scholes import black_scholes_call


def evaluate_black_scholes_model(
    model,
    scaler,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Evaluate bounded-fraction predictions as reconstructed call prices."""

    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.float32)

    if X_test.ndim != 2 or X_test.shape[1] != 4:
        raise ValueError("X_test must have shape (n_samples, 4).")
    if X_test.shape[0] == 0:
        raise ValueError("The test dataset cannot be empty.")
    if y_test.shape != (X_test.shape[0], 1):
        raise ValueError("y_test must have shape (n_samples, 1).")
    if not np.all(np.isfinite(X_test)) or not np.all(np.isfinite(y_test)):
        raise ValueError("Test data must contain only finite values.")

    X_raw = scaler.inverse_transform(X_test)
    log_moneyness = X_raw[:, 0]
    maturity = X_raw[:, 1]
    rate = X_raw[:, 2]
    volatility = X_raw[:, 3]

    spot = np.exp(log_moneyness)

    lower_bound = np.maximum(
        spot - np.exp(-rate * maturity), 0.0
    ).reshape(-1, 1)
    upper_bound = spot.reshape(-1, 1)
    width = upper_bound - lower_bound

    if not np.all(np.isfinite(width)) or np.any(width <= 0.0):
        raise ValueError("Call-price bounds must have a finite positive width.")

    analytical = black_scholes_call(
        S=spot,
        K=1.0,
        T=maturity,
        r=rate,
        sigma=volatility,
    ).reshape(-1, 1)

    fractions = np.asarray(model.predict(X_test, verbose=0), dtype=float)

    if fractions.shape != y_test.shape:
        raise ValueError("Model predictions must have shape (n_samples, 1).")
    if not np.all(np.isfinite(fractions)):
        raise ValueError("Model predictions must contain only finite values.")

    # A sigmoid model produces fractions in (0, 1). We deliberately do
    # not clip here, so diagnostics can detect invalid model outputs.
    predictions = lower_bound + width * fractions

    errors = predictions - y_test
    absolute_errors = np.abs(errors)

    lower_violations = predictions < lower_bound
    upper_violations = predictions > upper_bound

    groups = {
        "deep_out_of_money": log_moneyness < -0.20,
        "near_at_money": (
            (log_moneyness >= -0.20) & (log_moneyness <= 0.20)
        ),
        "deep_in_money": log_moneyness > 0.20,
    }

    grouped_metrics = {}
    for name, mask in groups.items():
        if np.any(mask):
            group_errors = errors[mask]
            grouped_metrics[name] = {
                "count": int(np.sum(mask)),
                "mae": float(np.mean(np.abs(group_errors))),
                "rmse": float(np.sqrt(np.mean(group_errors**2))),
                "max_absolute_error": float(np.max(np.abs(group_errors))),
            }

    return {
        "mse": float(np.mean(errors**2)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(absolute_errors)),
        "max_absolute_error": float(np.max(absolute_errors)),
        "mean_actual_price": float(np.mean(y_test)),
        "mean_predicted_price": float(np.mean(predictions)),
        "minimum_prediction": float(np.min(predictions)),
        "maximum_prediction": float(np.max(predictions)),
        "analytical_max_difference": float(
            np.max(np.abs(predictions - analytical))
        ),
        "negative_predictions": int(np.sum(predictions < 0.0)),
        "lower_bound_violations": int(np.sum(lower_violations)),
        "upper_bound_violations": int(np.sum(upper_violations)),
        "maximum_lower_bound_violation": float(
            np.max(np.maximum(lower_bound - predictions, 0.0))
        ),
        "maximum_upper_bound_violation": float(
            np.max(np.maximum(predictions - upper_bound, 0.0))
        ),
        "moneyness_groups": grouped_metrics,
    }
