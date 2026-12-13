import numpy as np
import pytest
import tensorflow as tf

from quant_finance.models import create_black_scholes_model


def test_model_input_and_output_shapes():
    model = create_black_scholes_model()

    assert model.input_shape == (None, 4)
    assert model.output_shape == (None, 1)


def test_model_architecture():
    model = create_black_scholes_model()

    dense_layers = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Dense)
    ]

    assert [layer.units for layer in dense_layers] == [64, 64, 32, 1]
    assert [layer.activation.__name__ for layer in dense_layers] == [
        "relu",
        "relu",
        "relu",
        "sigmoid",
    ]


def test_model_is_compiled():
    model = create_black_scholes_model()

    assert model.optimizer is not None
    assert model.loss == "mse"


def test_model_prediction_shape_and_boundedness():
    model = create_black_scholes_model()

    X = np.random.default_rng(42).normal(size=(16, 4)).astype(np.float32)
    predictions = model.predict(X, verbose=0)

    assert predictions.shape == (16, 1)
    assert np.all(np.isfinite(predictions))
    assert np.all(predictions > 0.0)
    assert np.all(predictions < 1.0)


def test_custom_input_dimension():
    model = create_black_scholes_model(input_dim=6)

    assert model.input_shape == (None, 6)


def test_custom_learning_rate():
    model = create_black_scholes_model(learning_rate=0.005)

    assert float(model.optimizer.learning_rate.numpy()) == pytest.approx(0.005)


@pytest.mark.parametrize("input_dim", [0, -1])
def test_invalid_input_dimension(input_dim):
    with pytest.raises(ValueError):
        create_black_scholes_model(input_dim=input_dim)


def test_non_integer_input_dimension():
    with pytest.raises(TypeError):
        create_black_scholes_model(input_dim=4.5)


def test_invalid_learning_rate():
    with pytest.raises(ValueError):
        create_black_scholes_model(learning_rate=0.0)
