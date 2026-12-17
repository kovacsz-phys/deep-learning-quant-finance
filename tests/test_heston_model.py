"""Tests for the Heston neural-network architecture."""

import numpy as np
import pytest
import tensorflow as tf

from quant_finance.models import create_heston_model


def test_heston_model_input_and_output_shapes():
    model = create_heston_model()

    assert model.input_shape == (None, 9)
    assert model.output_shape == (None, 1)


def test_heston_model_default_architecture():
    model = create_heston_model()

    dense_layers = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Dense)
    ]

    assert [layer.units for layer in dense_layers] == [128, 128, 64, 1]
    assert [layer.activation.__name__ for layer in dense_layers] == [
        "relu",
        "relu",
        "relu",
        "softplus",
    ]


def test_heston_model_is_compiled():
    model = create_heston_model()

    assert model.optimizer is not None
    assert model.loss == "mse"
    assert "mae" in model.metrics_names or len(model.metrics) > 0


def test_heston_model_predictions_are_finite_and_nonnegative():
    model = create_heston_model()

    features = np.random.default_rng(42).uniform(
        -1.0, 1.0, size=(32, 9)
    ).astype(np.float32)

    predictions = model.predict(features, verbose=0)

    assert predictions.shape == (32, 1)
    assert np.all(np.isfinite(predictions))
    assert np.all(predictions >= 0.0)


def test_custom_heston_architecture():
    model = create_heston_model(hidden_units=(64, 32, 16, 8))

    dense_layers = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Dense)
    ]

    assert [layer.units for layer in dense_layers] == [64, 32, 16, 8, 1]


def test_custom_learning_rate():
    model = create_heston_model(learning_rate=0.005)

    assert float(model.optimizer.learning_rate.numpy()) == pytest.approx(0.005)


def test_heston_model_initialization_is_reproducible():
    first = create_heston_model(seed=123)
    second = create_heston_model(seed=123)

    for first_weights, second_weights in zip(
        first.get_weights(), second.get_weights()
    ):
        np.testing.assert_array_equal(first_weights, second_weights)


def test_different_seeds_produce_different_initializations():
    first = create_heston_model(seed=123)
    second = create_heston_model(seed=456)

    assert any(
        not np.array_equal(first_weights, second_weights)
        for first_weights, second_weights in zip(
            first.get_weights(), second.get_weights()
        )
    )


@pytest.mark.parametrize(
    "hidden_units",
    [
        (),
        (0, 64),
        (-1, 32),
    ],
)
def test_invalid_hidden_layer_widths(hidden_units):
    with pytest.raises(ValueError):
        create_heston_model(hidden_units=hidden_units)


@pytest.mark.parametrize(
    "hidden_units",
    [
        [128, 64],
        (128, 64.5),
        (128, True),
    ],
)
def test_invalid_hidden_layer_types(hidden_units):
    with pytest.raises(TypeError):
        create_heston_model(hidden_units=hidden_units)


@pytest.mark.parametrize("learning_rate", [0.0, -0.1, float("nan"), float("inf")])
def test_invalid_learning_rate(learning_rate):
    with pytest.raises(ValueError):
        create_heston_model(learning_rate=learning_rate)


def test_non_numeric_learning_rate():
    with pytest.raises(TypeError):
        create_heston_model(learning_rate="0.001")


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_invalid_seed(seed):
    with pytest.raises((TypeError, ValueError)):
        create_heston_model(seed=seed)
