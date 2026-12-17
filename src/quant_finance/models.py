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


def create_heston_model(
    hidden_units: tuple[int, ...] = (128, 128, 64),
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> tf.keras.Model:
    """Create an MLP predicting normalized Heston European call prices.

    Inputs are the nine normalized Heston features in the order defined by
    quant_finance.heston_dataset.FEATURE_NAMES. The scalar output represents
    the normalized call price C/K.

    The softplus output activation enforces nonnegative predictions without
    imposing an artificial upper bound of one.
    """
    import math

    if not isinstance(hidden_units, tuple):
        raise TypeError("hidden_units must be a tuple of positive integers.")
    if not hidden_units:
        raise ValueError("hidden_units must contain at least one layer.")

    for units in hidden_units:
        if isinstance(units, bool) or not isinstance(units, int):
            raise TypeError("Every hidden-layer width must be an integer.")
        if units <= 0:
            raise ValueError("Every hidden-layer width must be positive.")

    if isinstance(learning_rate, bool) or not isinstance(
        learning_rate, (int, float)
    ):
        raise TypeError("learning_rate must be a real number.")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be finite and positive.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if seed < 0:
        raise ValueError("seed must be nonnegative.")

    layers = [tf.keras.Input(shape=(9,), name="heston_features")]

    for index, units in enumerate(hidden_units):
        layers.append(
            tf.keras.layers.Dense(
                units,
                activation="relu",
                kernel_initializer=tf.keras.initializers.GlorotUniform(
                    seed=seed + index
                ),
                name=f"hidden_{index + 1}",
            )
        )

    layers.append(
        tf.keras.layers.Dense(
            1,
            activation="softplus",
            kernel_initializer=tf.keras.initializers.GlorotUniform(
                seed=seed + len(hidden_units)
            ),
            name="normalized_call_price",
        )
    )

    model = tf.keras.Sequential(layers, name="heston_mlp")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )

    return model
