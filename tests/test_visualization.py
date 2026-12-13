"""Tests for neural-network option-pricing visualizations."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from quant_finance.black_scholes import black_scholes_call
from quant_finance.visualization import plot_black_scholes_diagnostics


class FakeModel:
    """A deterministic model returning bounded fractions."""

    def predict(self, X, verbose=0):
        return np.full((len(X), 1), 0.5, dtype=np.float32)


class FakeHistory:
    history = {
        "loss": [0.1, 0.05, 0.02],
        "val_loss": [0.12, 0.06, 0.03],
    }


@pytest.fixture
def visualization_data():
    rng = np.random.default_rng(42)

    X_raw = np.column_stack(
        [
            rng.uniform(-0.8, 0.8, 100),
            rng.uniform(0.1, 5.0, 100),
            rng.uniform(-0.01, 0.1, 100),
            rng.uniform(0.05, 0.8, 100),
        ]
    ).astype(np.float32)

    spot = np.exp(X_raw[:, 0])
    maturity = X_raw[:, 1]
    rate = X_raw[:, 2]
    volatility = X_raw[:, 3]

    y = black_scholes_call(
        S=spot,
        K=1.0,
        T=maturity,
        r=rate,
        sigma=volatility,
    ).reshape(-1, 1).astype(np.float32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw).astype(np.float32)

    return X_scaled, y, scaler


def test_visualization_creates_expected_files(
    tmp_path,
    visualization_data,
):
    X, y, scaler = visualization_data

    results = plot_black_scholes_diagnostics(
        model=FakeModel(),
        scaler=scaler,
        history=FakeHistory(),
        X_test=X,
        y_test=y,
        output_dir=tmp_path,
    )

    expected_figures = [
        "training_history.png",
        "predicted_vs_analytical.png",
        "error_vs_moneyness.png",
        "error_vs_maturity.png",
        "error_distribution.png",
        "worst_predictions.png",
    ]

    for filename in expected_figures:
        path = tmp_path / filename
        assert path.exists()
        assert path.stat().st_size > 0

    csv_path = tmp_path / "worst_predictions.csv"
    assert csv_path.exists()

    assert results["figures"] == expected_figures
    assert results["mean_absolute_error"] >= 0.0
    assert results["maximum_absolute_error"] >= 0.0


def test_worst_predictions_csv_contains_ten_rows(
    tmp_path,
    visualization_data,
):
    import pandas as pd

    X, y, scaler = visualization_data

    plot_black_scholes_diagnostics(
        FakeModel(),
        scaler,
        FakeHistory(),
        X,
        y,
        tmp_path,
    )

    worst = pd.read_csv(tmp_path / "worst_predictions.csv")

    assert len(worst) == 10
    assert "absolute_error" in worst.columns
    assert np.all(np.diff(worst["absolute_error"].to_numpy()) <= 0)


def test_visualization_rejects_invalid_input_shape(
    tmp_path,
    visualization_data,
):
    X, y, scaler = visualization_data

    with pytest.raises(ValueError, match="X_test"):
        plot_black_scholes_diagnostics(
            FakeModel(),
            scaler,
            FakeHistory(),
            X[:, :3],
            y,
            tmp_path,
        )


def test_visualization_rejects_empty_dataset(tmp_path):
    scaler = StandardScaler()
    scaler.fit(np.array([[0.0, 1.0, 0.05, 0.2]]))

    with pytest.raises(ValueError, match="empty"):
        plot_black_scholes_diagnostics(
            FakeModel(),
            scaler,
            FakeHistory(),
            np.empty((0, 4)),
            np.empty((0, 1)),
            tmp_path,
        )
