"""Sampling and preprocessing utilities for Heston-model datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.stats import qmc


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

FEATURE_NAMES: Final[tuple[str, ...]] = (
    "log_moneyness",
    "maturity",
    "risk_free_rate",
    "dividend_yield",
    "initial_variance",
    "mean_reversion_rate",
    "long_run_variance",
    "volatility_of_variance",
    "correlation",
)

FEATURE_COUNT: Final[int] = len(FEATURE_NAMES)

# Features sampled and normalized in logarithmic coordinates.
LOG_FEATURE_INDICES: Final[tuple[int, ...]] = (1, 4, 5, 6, 7)


@dataclass(frozen=True)
class HestonSamplingBounds:
    """Physical lower and upper bounds for the nine Heston input features."""

    lower: tuple[float, ...] = (
        -0.30, 0.05, -0.01, 0.00, 0.005, 0.30, 0.005, 0.05, -0.95
    )
    upper: tuple[float, ...] = (
        0.30, 5.00, 0.10, 0.08, 0.16, 5.00, 0.16, 1.00, 0.95
    )

    def __post_init__(self) -> None:
        lower = np.asarray(self.lower, dtype=np.float64)
        upper = np.asarray(self.upper, dtype=np.float64)

        if lower.shape != (FEATURE_COUNT,) or upper.shape != (FEATURE_COUNT,):
            raise ValueError(f"Bounds must each contain {FEATURE_COUNT} values.")

        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise ValueError("Sampling bounds must be finite.")

        if np.any(lower >= upper):
            raise ValueError("Every lower bound must be smaller than its upper bound.")

        for index in LOG_FEATURE_INDICES:
            if lower[index] <= 0.0:
                raise ValueError(
                    f"Lower bound for {FEATURE_NAMES[index]} must be positive."
                )


@dataclass(frozen=True)
class HestonInputSplits:
    """Training, validation, and test input arrays."""

    train: FloatArray
    validation: FloatArray
    test: FloatArray


def _validate_sample_count(n_samples: int) -> int:
    if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)):
        raise TypeError("n_samples must be an integer.")

    if n_samples <= 0 or (n_samples & (n_samples - 1)) != 0:
        raise ValueError("n_samples must be a positive power of two.")

    return int(n_samples)


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer.")

    if not 0 <= seed <= np.iinfo(np.uint32).max:
        raise ValueError("seed must be between 0 and 2**32 - 1.")

    return int(seed)


def _bounds_arrays(
    bounds: HestonSamplingBounds,
) -> tuple[FloatArray, FloatArray]:
    return (
        np.asarray(bounds.lower, dtype=np.float64),
        np.asarray(bounds.upper, dtype=np.float64),
    )


def _map_unit_cube(
    unit_samples: FloatArray,
    bounds: HestonSamplingBounds,
) -> FloatArray:
    """Map points from [0, 1]^9 into the physical Heston parameter domain."""
    lower, upper = _bounds_arrays(bounds)
    samples = np.empty_like(unit_samples)

    for index in range(FEATURE_COUNT):
        if index in LOG_FEATURE_INDICES:
            log_lower = np.log(lower[index])
            log_upper = np.log(upper[index])
            samples[:, index] = np.exp(
                log_lower
                + unit_samples[:, index] * (log_upper - log_lower)
            )
        else:
            samples[:, index] = (
                lower[index]
                + unit_samples[:, index] * (upper[index] - lower[index])
            )

    return samples


def sample_heston_inputs(
    n_samples: int,
    seed: int = 12345,
    bounds: HestonSamplingBounds | None = None,
) -> FloatArray:
    """Generate reproducible Heston inputs using scrambled Sobol sampling.

    Feature order:
        log(S/K), T, r, q, v0, kappa, theta, xi, rho

    Positive parameters with wide ranges are sampled uniformly in log space.
    """
    n_samples = _validate_sample_count(n_samples)
    seed = _validate_seed(seed)
    bounds = bounds or HestonSamplingBounds()

    exponent = int(np.log2(n_samples))
    sampler = qmc.Sobol(d=FEATURE_COUNT, scramble=True, seed=seed)
    unit_samples = sampler.random_base2(m=exponent)

    return _map_unit_cube(unit_samples, bounds)


def _validate_feature_matrix(features: FloatArray) -> FloatArray:
    array = np.asarray(features, dtype=np.float64)

    if array.ndim != 2 or array.shape[1] != FEATURE_COUNT:
        raise ValueError(
            f"Features must have shape (n_samples, {FEATURE_COUNT})."
        )

    if array.shape[0] == 0:
        raise ValueError("Feature matrix must contain at least one sample.")

    if not np.all(np.isfinite(array)):
        raise ValueError("Features must contain only finite values.")

    return array


def normalize_heston_features(
    features: FloatArray,
    bounds: HestonSamplingBounds | None = None,
) -> FloatArray:
    """Normalize physical Heston features to [-1, 1]."""
    features = _validate_feature_matrix(features)
    bounds = bounds or HestonSamplingBounds()
    lower, upper = _bounds_arrays(bounds)

    transformed = features.copy()
    transformed_lower = lower.copy()
    transformed_upper = upper.copy()

    for index in LOG_FEATURE_INDICES:
        if np.any(features[:, index] <= 0.0):
            raise ValueError(
                f"{FEATURE_NAMES[index]} must be positive for log normalization."
            )
        if np.any(features[:, index] < lower[index]) or np.any(
            features[:, index] > upper[index]
        ):
            raise ValueError(
                f"{FEATURE_NAMES[index]} contains values outside its bounds."
            )

        transformed[:, index] = np.log(features[:, index])
        transformed_lower[index] = np.log(lower[index])
        transformed_upper[index] = np.log(upper[index])

    if np.any(features < lower) or np.any(features > upper):
        raise ValueError("Features contain values outside the specified bounds.")

    return (
        2.0
        * (transformed - transformed_lower)
        / (transformed_upper - transformed_lower)
        - 1.0
    )


def denormalize_heston_features(
    normalized_features: FloatArray,
    bounds: HestonSamplingBounds | None = None,
) -> FloatArray:
    """Convert normalized Heston features in [-1, 1] to physical coordinates."""
    normalized = _validate_feature_matrix(normalized_features)

    if np.any(normalized < -1.0 - 1e-12) or np.any(normalized > 1.0 + 1e-12):
        raise ValueError("Normalized features must lie in [-1, 1].")

    bounds = bounds or HestonSamplingBounds()
    lower, upper = _bounds_arrays(bounds)

    transformed_lower = lower.copy()
    transformed_upper = upper.copy()

    for index in LOG_FEATURE_INDICES:
        transformed_lower[index] = np.log(lower[index])
        transformed_upper[index] = np.log(upper[index])

    transformed = (
        0.5 * (normalized + 1.0)
        * (transformed_upper - transformed_lower)
        + transformed_lower
    )

    result = transformed.copy()
    for index in LOG_FEATURE_INDICES:
        result[:, index] = np.exp(transformed[:, index])

    return result


def feller_condition_mask(features: FloatArray) -> BoolArray:
    """Return True where 2*kappa*theta >= xi**2.

    The mask is diagnostic only. It does not filter or reject samples.
    """
    features = _validate_feature_matrix(features)

    kappa = features[:, 5]
    theta = features[:, 6]
    xi = features[:, 7]

    return 2.0 * kappa * theta >= xi**2


def generate_heston_input_splits(
    train_samples: int = 65_536,
    validation_samples: int = 8_192,
    test_samples: int = 8_192,
    seed: int = 12345,
    bounds: HestonSamplingBounds | None = None,
) -> HestonInputSplits:
    """Generate independent, reproducible Sobol sequences for each data split."""
    train_samples = _validate_sample_count(train_samples)
    validation_samples = _validate_sample_count(validation_samples)
    test_samples = _validate_sample_count(test_samples)
    seed = _validate_seed(seed)

    if seed > np.iinfo(np.uint32).max - 2:
        raise ValueError("seed must leave room for the three split seeds.")

    bounds = bounds or HestonSamplingBounds()

    return HestonInputSplits(
        train=sample_heston_inputs(train_samples, seed, bounds),
        validation=sample_heston_inputs(validation_samples, seed + 1, bounds),
        test=sample_heston_inputs(test_samples, seed + 2, bounds),
    )
