"""Visualization and error analysis for neural-network option pricing."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quant_finance.black_scholes import black_scholes_call


def plot_black_scholes_diagnostics(
    model,
    scaler,
    history,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: str | Path = "reports/figures",
) -> dict:
    """
    Generate diagnostic plots and a CSV of the worst predictions.

    The model predicts a fraction of the theoretical call-price bounds.
    This function reconstructs normalized call prices before evaluating
    prediction errors.
    """

    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.float64)

    if X_test.ndim != 2 or X_test.shape[1] != 4:
        raise ValueError("X_test must have shape (n_samples, 4).")

    if X_test.shape[0] == 0:
        raise ValueError("The test dataset cannot be empty.")

    if y_test.shape != (X_test.shape[0], 1):
        raise ValueError("y_test must have shape (n_samples, 1).")

    if not np.all(np.isfinite(X_test)) or not np.all(np.isfinite(y_test)):
        raise ValueError("Test data must contain only finite values.")

    if not hasattr(history, "history"):
        raise ValueError("history must provide a history dictionary.")

    history_data = history.history

    if "loss" not in history_data or "val_loss" not in history_data:
        raise ValueError("Training history must contain loss and val_loss.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = scaler.inverse_transform(X_test)

    log_moneyness = raw[:, 0]
    maturity = raw[:, 1]
    rate = raw[:, 2]
    volatility = raw[:, 3]

    spot = np.exp(log_moneyness)

    lower = np.maximum(
        spot - np.exp(-rate * maturity), 0.0
    ).reshape(-1, 1)

    upper = spot.reshape(-1, 1)
    width = upper - lower

    if not np.all(np.isfinite(width)) or np.any(width <= 0):
        raise ValueError("Call-price bounds must have finite positive width.")

    fractions = np.asarray(
        model.predict(X_test, verbose=0),
        dtype=np.float64,
    )

    if fractions.shape != y_test.shape:
        raise ValueError("Model predictions must have shape (n_samples, 1).")

    if not np.all(np.isfinite(fractions)):
        raise ValueError("Model predictions must be finite.")

    predictions = lower + width * fractions

    analytical = black_scholes_call(
        S=spot,
        K=1.0,
        T=maturity,
        r=rate,
        sigma=volatility,
    ).reshape(-1, 1)

    actual = y_test.reshape(-1)
    predicted = predictions.reshape(-1)
    theoretical = analytical.reshape(-1)

    errors = predicted - actual
    absolute_errors = np.abs(errors)

    # 1. Training and validation loss.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(history_data["loss"], label="Training loss")
    ax.plot(history_data["val_loss"], label="Validation loss")

    ax.set(
        title="Neural Network Training History",
        xlabel="Epoch",
        ylabel="Mean squared error (bounded price fraction)",
    )
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "training_history.png", dpi=160)
    plt.close(fig)

    # 2. Predicted prices versus analytical Black-Scholes prices.
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        theoretical,
        predicted,
        s=9,
        alpha=0.35,
        label="Neural-network predictions",
    )

    limits = [
        min(float(theoretical.min()), float(predicted.min())),
        max(float(theoretical.max()), float(predicted.max())),
    ]

    ax.plot(limits, limits, "k--", label="Perfect prediction")

    ax.set(
        title="Predicted vs Analytical Call Prices",
        xlabel="Analytical Black-Scholes price",
        ylabel="Neural-network price",
    )
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_dir / "predicted_vs_analytical.png", dpi=160)
    plt.close(fig)

    # 3. Signed prediction error versus log-moneyness.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(log_moneyness, errors, s=9, alpha=0.35)
    ax.axhline(0.0, color="black", linestyle="--")

    ax.set(
        title="Prediction Error vs Log-Moneyness",
        xlabel="Log-moneyness: log(S/K)",
        ylabel="Predicted - actual normalized call price",
    )
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "error_vs_moneyness.png", dpi=160)
    plt.close(fig)

    # 4. Signed prediction error versus maturity.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(maturity, errors, s=9, alpha=0.35)
    ax.axhline(0.0, color="black", linestyle="--")

    ax.set(
        title="Prediction Error vs Time to Maturity",
        xlabel="Time to maturity (years)",
        ylabel="Predicted - actual normalized call price",
    )
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "error_vs_maturity.png", dpi=160)
    plt.close(fig)

    # 5. Absolute prediction error distribution.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(absolute_errors, bins=60, edgecolor="black", alpha=0.75)

    ax.set(
        title="Distribution of Absolute Prediction Errors",
        xlabel="Absolute normalized call-price error",
        ylabel="Frequency",
    )
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "error_distribution.png", dpi=160)
    plt.close(fig)

    # 6. Ten worst predictions.
    worst_indices = np.argsort(absolute_errors)[-10:][::-1]

    worst = pd.DataFrame(
        {
            "test_index": worst_indices,
            "log_moneyness": log_moneyness[worst_indices],
            "maturity": maturity[worst_indices],
            "rate": rate[worst_indices],
            "volatility": volatility[worst_indices],
            "analytical_price": theoretical[worst_indices],
            "actual_price": actual[worst_indices],
            "predicted_price": predicted[worst_indices],
            "signed_error": errors[worst_indices],
            "absolute_error": absolute_errors[worst_indices],
        }
    )

    worst.to_csv(output_dir / "worst_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))

    positions = np.arange(len(worst))
    ax.bar(positions, worst["absolute_error"])

    ax.set(
        title="Ten Worst Neural-Network Predictions",
        xlabel="Prediction (ranked by absolute error)",
        ylabel="Absolute normalized call-price error",
        xticks=positions,
        xticklabels=[
            str(int(index)) for index in worst["test_index"]
        ],
    )
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "worst_predictions.png", dpi=160)
    plt.close(fig)

    return {
        "output_directory": str(output_dir),
        "figures": [
            "training_history.png",
            "predicted_vs_analytical.png",
            "error_vs_moneyness.png",
            "error_vs_maturity.png",
            "error_distribution.png",
            "worst_predictions.png",
        ],
        "worst_predictions_csv": "worst_predictions.csv",
        "mean_absolute_error": float(np.mean(absolute_errors)),
        "maximum_absolute_error": float(np.max(absolute_errors)),
    }
