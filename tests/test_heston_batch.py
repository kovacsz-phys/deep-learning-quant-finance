"""Tests for the vectorized Python Heston pricing interface."""

import numpy as np
import pytest

from quant_finance import HestonParameters, heston_call, heston_call_batch


@pytest.fixture
def reference_parameters():
    return HestonParameters(0.04, 2.0, 0.04, 0.30, -0.70)


def sample_features():
    return np.array(
        [
            [0.0, 1.0, 0.05, 0.02, 0.04, 2.0, 0.04, 0.30, -0.70],
            [np.log(1.1), 2.0, 0.03, 0.01, 0.04, 2.0, 0.04, 0.30, -0.70],
            [np.log(0.8), 0.5, 0.04, 0.00, 0.04, 2.0, 0.04, 0.30, -0.70],
        ],
        dtype=np.float64,
    )


def test_batch_matches_scalar_prices(reference_parameters):
    features = sample_features()

    batch = heston_call_batch(
        features,
        integration_steps=10_000,
        integration_upper=200.0,
    )

    scalar = np.array(
        [
            heston_call(
                np.exp(row[0]),
                1.0,
                row[2],
                row[3],
                row[1],
                HestonParameters(*row[4:9]),
                integration_steps=10_000,
                integration_upper=200.0,
            )
            for row in features
        ]
    )

    assert batch.shape == (len(features),)
    assert batch.dtype == np.float64
    assert np.all(np.isfinite(batch))
    np.testing.assert_allclose(batch, scalar, rtol=0.0, atol=1e-12)


def test_batch_accepts_non_contiguous_input():
    features = np.zeros((3, 18), dtype=np.float64)
    features[:, ::2] = sample_features()
    non_contiguous = features[:, ::2]

    assert not non_contiguous.flags.c_contiguous

    result = heston_call_batch(
        non_contiguous,
        integration_steps=10_000,
        integration_upper=200.0,
    )

    assert result.shape == (3,)
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize(
    "features",
    [
        np.zeros(9),
        np.zeros((2, 8)),
        np.zeros((2, 10)),
        np.empty((0, 9)),
    ],
)
def test_batch_rejects_invalid_shapes(features):
    with pytest.raises(ValueError):
        heston_call_batch(features)


def test_batch_rejects_non_finite_features():
    features = sample_features()
    features[1, 4] = np.nan

    with pytest.raises(ValueError, match="finite"):
        heston_call_batch(features)


def test_batch_rejects_invalid_heston_parameters():
    features = sample_features()
    features[1, 8] = 1.1

    with pytest.raises(ValueError):
        heston_call_batch(features)


def test_batch_rejects_invalid_market_inputs():
    features = sample_features()
    features[1, 1] = -1.0

    with pytest.raises(ValueError):
        heston_call_batch(features)


def test_batch_accepts_list_input():
    result = heston_call_batch(sample_features().tolist())

    assert result.shape == (3,)
    assert np.all(np.isfinite(result))
