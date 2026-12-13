"""Synthetic option-pricing dataset generation."""

import numpy as np

from quant_finance.black_scholes import black_scholes_call


def generate_option_dataset(
    n_samples: int = 100_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic European call option data.

    Features:
        1. Log-moneyness: log(S / K)
        2. Time to maturity: T
        3. Risk-free interest rate: r
        4. Volatility: sigma

    Target:
        Normalized call price: C / K

    Parameters
    ----------
    n_samples : int
        Number of option contracts to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    X : ndarray, shape (n_samples, 4)
        Input features, stored as float32.
    y : ndarray, shape (n_samples, 1)
        Normalized option prices, stored as float32.
    """

    if not isinstance(n_samples, (int, np.integer)) or isinstance(
        n_samples, (bool, np.bool_)
    ):
        raise TypeError("n_samples must be an integer.")

    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")

    rng = np.random.default_rng(seed)

    log_moneyness = rng.uniform(-1.0, 1.0, n_samples)
    maturity = rng.uniform(0.05, 5.0, n_samples)
    interest_rate = rng.uniform(-0.01, 0.10, n_samples)
    volatility = rng.uniform(0.05, 0.80, n_samples)

    # Set K = 1. Then S = exp(log(S/K)).
    # The resulting call price is already normalized by K.
    spot = np.exp(log_moneyness)
    strike = 1.0

    call_prices = black_scholes_call(
        S=spot,
        K=strike,
        T=maturity,
        r=interest_rate,
        sigma=volatility,
    )

    X = np.column_stack(
        [
            log_moneyness,
            maturity,
            interest_rate,
            volatility,
        ]
    ).astype(np.float32)

    y = call_prices.reshape(-1, 1).astype(np.float32)

    return X, y
