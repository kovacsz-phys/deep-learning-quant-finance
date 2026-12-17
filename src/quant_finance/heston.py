"""Python interface to the C++ analytical Heston pricing engine."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from quant_finance import _heston_cpp


@dataclass(frozen=True)
class HestonParameters:
    """Parameters of the Heston stochastic-volatility model."""

    initial_variance: float
    mean_reversion_rate: float
    long_run_variance: float
    volatility_of_variance: float
    correlation: float

    def _to_cpp(self) -> _heston_cpp.HestonParameters:
        """Convert to the corresponding C++ parameter object."""
        return _heston_cpp.HestonParameters(
            self.initial_variance,
            self.mean_reversion_rate,
            self.long_run_variance,
            self.volatility_of_variance,
            self.correlation,
        )


def heston_call(
    spot: float,
    strike: float,
    rate: float,
    dividend_yield: float,
    maturity: float,
    parameters: HestonParameters,
    integration_steps: int = 10_000,
    integration_upper: float = 200.0,
) -> float:
    """Price a European call using the C++ analytical Heston engine."""
    if not isinstance(parameters, HestonParameters):
        raise TypeError("parameters must be a HestonParameters instance")

    return float(
        _heston_cpp.heston_call(
            spot,
            strike,
            rate,
            dividend_yield,
            maturity,
            parameters._to_cpp(),
            integration_steps,
            integration_upper,
        )
    )


def heston_put(
    spot: float,
    strike: float,
    rate: float,
    dividend_yield: float,
    maturity: float,
    parameters: HestonParameters,
    integration_steps: int = 10_000,
    integration_upper: float = 200.0,
) -> float:
    """Price a European put using the C++ analytical Heston engine."""
    if not isinstance(parameters, HestonParameters):
        raise TypeError("parameters must be a HestonParameters instance")

    return float(
        _heston_cpp.heston_put(
            spot,
            strike,
            rate,
            dividend_yield,
            maturity,
            parameters._to_cpp(),
            integration_steps,
            integration_upper,
        )
    )


def heston_call_batch(
    features: NDArray[np.float64],
    integration_steps: int = 10_000,
    integration_upper: float = 200.0,
) -> NDArray[np.float64]:
    """Price a batch of Heston calls from an (N, 9) physical input matrix.

    Columns:
        log(S/K), T, r, q, v0, kappa, theta, xi, rho.

    The strike is set to one, so returned prices are normalized call
    prices C/K.
    """
    array = np.asarray(features, dtype=np.float64)

    if array.ndim != 2 or array.shape[1] != 9:
        raise ValueError("Features must have shape (n_samples, 9).")

    if array.shape[0] == 0:
        raise ValueError("Feature matrix must contain at least one sample.")

    if not np.all(np.isfinite(array)):
        raise ValueError("Features must contain only finite values.")

    array = np.ascontiguousarray(array)

    return np.asarray(
        _heston_cpp.heston_call_batch(
            array,
            integration_steps,
            integration_upper,
        ),
        dtype=np.float64,
    )
