"""Neural-network architectures for quantitative finance."""

import tensorflow as tf


def create_black_scholes_model(
    input_dim: int = 4,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Create an MLP predicting a bounded call-price fraction."""

    if not isinstance(input_dim, int) or isinstance(input_dim, bool):
        raise TypeError("input_dim must be an integer.")
    if input_dim <= 0:
        raise ValueError("input_dim must be positive.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ],
        name="black_scholes_mlp",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model
