"""Python interface to the C++ analytical Heston pricing engine."""

from dataclasses import dataclass

from quant_finance import _heston_cpp


@dataclass(frozen=True)
class HestonParameters:
    """Parameters of the Heston stochastic-volatility model.

    Attributes:
        initial_variance: Initial instantaneous variance (v0).
        mean_reversion_rate: Variance mean-reversion speed (kappa).
        long_run_variance: Long-run variance level (theta).
        volatility_of_variance: Volatility of variance (xi).
        correlation: Correlation between asset and variance Brownian motions.
    """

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
