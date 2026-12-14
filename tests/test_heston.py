"""Tests for the Python Heston pricing interface."""

import math

import pytest

from quant_finance import HestonParameters, heston_call, heston_put


@pytest.fixture
def reference_parameters():
    return HestonParameters(
        initial_variance=0.04,
        mean_reversion_rate=2.0,
        long_run_variance=0.04,
        volatility_of_variance=0.30,
        correlation=-0.70,
    )


def test_reference_call_price(reference_parameters):
    price = heston_call(
        100.0, 100.0, 0.05, 0.02, 1.0, reference_parameters
    )

    assert price == pytest.approx(9.0595068947, abs=1e-8)


def test_reference_put_price(reference_parameters):
    price = heston_put(
        100.0, 100.0, 0.05, 0.02, 1.0, reference_parameters
    )

    assert price == pytest.approx(6.1625820141, abs=1e-8)


def test_put_call_parity(reference_parameters):
    spot = 100.0
    strike = 100.0
    rate = 0.05
    dividend_yield = 0.02
    maturity = 1.0

    call = heston_call(
        spot, strike, rate, dividend_yield, maturity,
        reference_parameters,
    )
    put = heston_put(
        spot, strike, rate, dividend_yield, maturity,
        reference_parameters,
    )

    parity_residual = (
        call
        - put
        - spot * math.exp(-dividend_yield * maturity)
        + strike * math.exp(-rate * maturity)
    )

    assert parity_residual == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize(
    ("spot", "strike", "maturity"),
    [
        (0.0, 100.0, 1.0),
        (100.0, 0.0, 1.0),
        (100.0, 100.0, 0.0),
        (100.0, 100.0, -1.0),
    ],
)
def test_invalid_market_inputs_raise_value_error(
    reference_parameters, spot, strike, maturity
):
    with pytest.raises(ValueError):
        heston_call(
            spot, strike, 0.05, 0.02, maturity,
            reference_parameters,
        )


@pytest.mark.parametrize(
    "parameters",
    [
        HestonParameters(-0.01, 2.0, 0.04, 0.30, -0.70),
        HestonParameters(0.04, -2.0, 0.04, 0.30, -0.70),
        HestonParameters(0.04, 2.0, -0.04, 0.30, -0.70),
        HestonParameters(0.04, 2.0, 0.04, -0.30, -0.70),
        HestonParameters(0.04, 2.0, 0.04, 0.30, 1.10),
    ],
)
def test_invalid_heston_parameters_raise_value_error(parameters):
    with pytest.raises(ValueError):
        heston_call(100.0, 100.0, 0.05, 0.02, 1.0, parameters)


def test_zero_volatility_of_variance_matches_black_scholes():
    """When xi=0 and v0=theta, Heston reduces to Black-Scholes."""
    parameters = HestonParameters(
        initial_variance=0.04,
        mean_reversion_rate=2.0,
        long_run_variance=0.04,
        volatility_of_variance=0.0,
        correlation=-0.70,
    )

    spot = 100.0
    strike = 100.0
    rate = 0.05
    dividend_yield = 0.02
    maturity = 1.0
    volatility = 0.20

    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * volatility**2) * maturity
    ) / (volatility * math.sqrt(maturity))
    d2 = d1 - volatility * math.sqrt(maturity)

    normal_cdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    black_scholes_call = (
        spot * math.exp(-dividend_yield * maturity) * normal_cdf(d1)
        - strike * math.exp(-rate * maturity) * normal_cdf(d2)
    )

    heston_price = heston_call(
        spot, strike, rate, dividend_yield, maturity, parameters
    )

    assert heston_price == pytest.approx(black_scholes_call, abs=1e-8)


def test_non_heston_parameters_argument_raises_type_error():
    with pytest.raises(TypeError, match="HestonParameters"):
        heston_call(100.0, 100.0, 0.05, 0.02, 1.0, object())


def test_custom_integration_settings(reference_parameters):
    default_price = heston_call(
        100.0, 100.0, 0.05, 0.02, 1.0, reference_parameters
    )
    refined_price = heston_call(
        100.0, 100.0, 0.05, 0.02, 1.0,
        reference_parameters,
        integration_steps=20_000,
        integration_upper=200.0,
    )

    assert refined_price == pytest.approx(default_price, abs=1e-7)
