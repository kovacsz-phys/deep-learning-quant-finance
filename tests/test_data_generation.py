import numpy as np
import pytest

from quant_finance.black_scholes import black_scholes_call
from quant_finance.data_generation import generate_option_dataset


def test_dataset_shapes():
    X, y = generate_option_dataset(n_samples=1_000)

    assert X.shape == (1_000, 4)
    assert y.shape == (1_000, 1)


def test_dataset_uses_float32():
    X, y = generate_option_dataset(n_samples=100)

    assert X.dtype == np.float32
    assert y.dtype == np.float32


def test_dataset_is_reproducible():
    X1, y1 = generate_option_dataset(n_samples=500, seed=123)
    X2, y2 = generate_option_dataset(n_samples=500, seed=123)

    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)


def test_different_seeds_produce_different_datasets():
    X1, y1 = generate_option_dataset(n_samples=100, seed=123)
    X2, y2 = generate_option_dataset(n_samples=100, seed=456)

    assert not np.array_equal(X1, X2)
    assert not np.array_equal(y1, y2)


def test_features_respect_sampling_ranges():
    X, _ = generate_option_dataset(n_samples=10_000)

    log_moneyness = X[:, 0]
    maturity = X[:, 1]
    interest_rate = X[:, 2]
    volatility = X[:, 3]

    assert np.all((-1.0 <= log_moneyness) & (log_moneyness <= 1.0))
    assert np.all((0.05 <= maturity) & (maturity <= 5.0))
    assert np.all((-0.01 <= interest_rate) & (interest_rate <= 0.10))
    assert np.all((0.05 <= volatility) & (volatility <= 0.80))


def test_target_prices_are_nonnegative_and_finite():
    _, y = generate_option_dataset(n_samples=10_000)

    assert np.all(np.isfinite(y))
    assert np.all(y >= 0.0)


def test_targets_match_black_scholes_formula():
    X, y = generate_option_dataset(n_samples=100, seed=42)

    log_moneyness = X[:, 0]
    maturity = X[:, 1]
    interest_rate = X[:, 2]
    volatility = X[:, 3]

    expected = black_scholes_call(
        S=np.exp(log_moneyness),
        K=1.0,
        T=maturity,
        r=interest_rate,
        sigma=volatility,
    )

    np.testing.assert_allclose(
        y[:, 0],
        expected,
        rtol=1e-6,
        atol=1e-7,
    )


@pytest.mark.parametrize("n_samples", [0, -1])
def test_invalid_sample_count_raises_value_error(n_samples):
    with pytest.raises(ValueError):
        generate_option_dataset(n_samples=n_samples)


@pytest.mark.parametrize("n_samples", [1.5, "100", True])
def test_non_integer_sample_count_raises_type_error(n_samples):
    with pytest.raises(TypeError):
        generate_option_dataset(n_samples=n_samples)
