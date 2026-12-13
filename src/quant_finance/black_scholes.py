"""Analytical Black-Scholes option pricing."""

import numpy as np
from scipy.special import ndtr


def black_scholes_call(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float | np.ndarray,
    sigma: float | np.ndarray,
) -> float | np.ndarray:
    """
    Calculate European call option prices using the Black-Scholes model.

    Inputs follow NumPy broadcasting rules. At expiry, the option value
    equals its intrinsic value: max(S - K, 0).
    """

    S, K, T, r, sigma = np.broadcast_arrays(
        np.asarray(S, dtype=float),
        np.asarray(K, dtype=float),
        np.asarray(T, dtype=float),
        np.asarray(r, dtype=float),
        np.asarray(sigma, dtype=float),
    )

    if not all(
        np.all(np.isfinite(x))
        for x in (S, K, T, r, sigma)
    ):
        raise ValueError("All inputs must be finite.")

    if np.any(S <= 0):
        raise ValueError("Underlying price S must be positive.")

    if np.any(K <= 0):
        raise ValueError("Strike price K must be positive.")

    if np.any(T < 0):
        raise ValueError("Time to maturity T cannot be negative.")

    if np.any(sigma <= 0):
        raise ValueError("Volatility sigma must be positive.")

    # Start with intrinsic value, which is also the expiry value.
    prices = np.maximum(S - K, 0.0)

    # Calculate Black-Scholes prices for positive maturities.
    active = T > 0

    sqrt_T = np.sqrt(np.where(active, T, 1.0))

    d1 = (
        np.log(S / K)
        + (r + 0.5 * sigma**2) * T
    ) / (sigma * sqrt_T)

    d2 = d1 - sigma * sqrt_T

    bs_prices = (
        S * ndtr(d1)
        - K * np.exp(-r * T) * ndtr(d2)
    )

    prices = np.where(active, bs_prices, prices)

    if prices.ndim == 0:
        return float(prices)

    return prices
