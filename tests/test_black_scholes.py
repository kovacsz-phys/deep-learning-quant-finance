import numpy as np
import pytest

from quant_finance.black_scholes import black_scholes_call


def test_known_black_scholes_call_price():
    price = black_scholes_call(
        S=100.0,
        K=100.0,
        T=1.0,
        r=0.05,
        sigma=0.20,
    )

    assert price == pytest.approx(10.450583572185565, abs=1e-10)


def test_call_price_at_expiry_in_the_money():
    price = black_scholes_call(
        S=110.0,
        K=100.0,
        T=0.0,
        r=0.05,
        sigma=0.20,
    )

    assert price == pytest.approx(10.0)


def test_call_price_at_expiry_out_of_the_money():
    price = black_scholes_call(
        S=90.0,
        K=100.0,
        T=0.0,
        r=0.05,
        sigma=0.20,
    )

    assert price == pytest.approx(0.0)


def test_call_price_is_nonnegative():
    price = black_scholes_call(100.0, 110.0, 1.0, 0.05, 0.20)

    assert price >= 0.0


def test_call_price_respects_lower_bound():
    S, K, T, r, sigma = 100.0, 95.0, 1.0, 0.05, 0.20

    price = black_scholes_call(S, K, T, r, sigma)
    lower_bound = max(S - K * np.exp(-r * T), 0.0)

    assert price >= lower_bound


def test_vectorized_pricing():
    prices = black_scholes_call(
        S=np.array([90.0, 100.0, 110.0]),
        K=100.0,
        T=1.0,
        r=0.05,
        sigma=0.20,
    )

    assert prices.shape == (3,)
    assert np.all(prices >= 0.0)

    expected = np.array([
        black_scholes_call(90.0, 100.0, 1.0, 0.05, 0.20),
        black_scholes_call(100.0, 100.0, 1.0, 0.05, 0.20),
        black_scholes_call(110.0, 100.0, 1.0, 0.05, 0.20),
    ])

    np.testing.assert_allclose(prices, expected)


def test_numpy_broadcasting():
    prices = black_scholes_call(
        S=np.array([[90.0], [100.0], [110.0]]),
        K=np.array([90.0, 100.0, 110.0]),
        T=1.0,
        r=0.05,
        sigma=0.20,
    )

    assert prices.shape == (3, 3)


@pytest.mark.parametrize(
    "arguments",
    [
        (0.0, 100.0, 1.0, 0.05, 0.20),
        (100.0, 0.0, 1.0, 0.05, 0.20),
        (100.0, 100.0, -1.0, 0.05, 0.20),
        (100.0, 100.0, 1.0, 0.05, 0.0),
        (100.0, 100.0, 1.0, 0.05, -0.20),
    ],
)
def test_invalid_inputs_raise_value_error(arguments):
    with pytest.raises(ValueError):
        black_scholes_call(*arguments)


def test_non_finite_input_raises_value_error():
    with pytest.raises(ValueError):
        black_scholes_call(
            S=np.nan,
            K=100.0,
            T=1.0,
            r=0.05,
            sigma=0.20,
        )
