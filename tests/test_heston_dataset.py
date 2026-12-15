import numpy as np
import pytest

from quant_finance.heston_dataset import (
    FEATURE_COUNT,
    FEATURE_NAMES,
    HestonSamplingBounds,
    denormalize_heston_features,
    feller_condition_mask,
    generate_heston_input_splits,
    normalize_heston_features,
    sample_heston_inputs,
)


def test_feature_definition():
    assert FEATURE_COUNT == 9
    assert len(FEATURE_NAMES) == 9
    assert FEATURE_NAMES[0] == "log_moneyness"
    assert FEATURE_NAMES[-1] == "correlation"


def test_sample_shape():
    samples = sample_heston_inputs(256, seed=10)
    assert samples.shape == (256, FEATURE_COUNT)


def test_sampling_is_reproducible():
    first = sample_heston_inputs(256, seed=123)
    second = sample_heston_inputs(256, seed=123)
    np.testing.assert_array_equal(first, second)


def test_different_seeds_produce_different_samples():
    first = sample_heston_inputs(256, seed=123)
    second = sample_heston_inputs(256, seed=124)
    assert not np.array_equal(first, second)


def test_samples_respect_default_bounds():
    samples = sample_heston_inputs(1024, seed=42)
    bounds = HestonSamplingBounds()

    lower = np.asarray(bounds.lower)
    upper = np.asarray(bounds.upper)

    assert np.all(samples >= lower)
    assert np.all(samples <= upper)


def test_log_sampled_features_are_positive():
    samples = sample_heston_inputs(512, seed=5)

    for index in (1, 4, 5, 6, 7):
        assert np.all(samples[:, index] > 0.0)


def test_log_moneyness_is_not_stock_price():
    samples = sample_heston_inputs(128, seed=7)
    assert np.all(samples[:, 0] >= -0.30)
    assert np.all(samples[:, 0] <= 0.30)


@pytest.mark.parametrize("n_samples", [0, -1, 3, 100, 1000])
def test_sample_count_must_be_positive_power_of_two(n_samples):
    with pytest.raises(ValueError):
        sample_heston_inputs(n_samples)


def test_sample_count_must_be_integer():
    with pytest.raises(TypeError):
        sample_heston_inputs(16.0)


def test_seed_must_be_integer():
    with pytest.raises(TypeError):
        sample_heston_inputs(16, seed=1.5)


def test_seed_must_be_nonnegative():
    with pytest.raises(ValueError):
        sample_heston_inputs(16, seed=-1)


def test_normalization_maps_samples_to_unit_interval():
    samples = sample_heston_inputs(1024, seed=19)
    normalized = normalize_heston_features(samples)

    assert normalized.shape == samples.shape
    assert np.all(normalized >= -1.0 - 1e-12)
    assert np.all(normalized <= 1.0 + 1e-12)


def test_normalization_round_trip():
    samples = sample_heston_inputs(1024, seed=20)
    normalized = normalize_heston_features(samples)
    recovered = denormalize_heston_features(normalized)

    np.testing.assert_allclose(recovered, samples, rtol=1e-12, atol=1e-12)


def test_custom_bounds_are_supported():
    bounds = HestonSamplingBounds(
        lower=(-0.2, 0.1, 0.0, 0.0, 0.01, 0.5, 0.01, 0.1, -0.8),
        upper=(0.2, 3.0, 0.08, 0.05, 0.10, 4.0, 0.10, 0.8, 0.8),
    )

    samples = sample_heston_inputs(256, seed=21, bounds=bounds)
    normalized = normalize_heston_features(samples, bounds)
    recovered = denormalize_heston_features(normalized, bounds)

    np.testing.assert_allclose(recovered, samples, rtol=1e-12, atol=1e-12)
    assert np.all(samples >= np.asarray(bounds.lower))
    assert np.all(samples <= np.asarray(bounds.upper))


def test_invalid_bounds_shape_is_rejected():
    with pytest.raises(ValueError):
        HestonSamplingBounds(lower=(0.0, 1.0), upper=(1.0, 2.0))


def test_invalid_logarithmic_lower_bound_is_rejected():
    with pytest.raises(ValueError):
        HestonSamplingBounds(
            lower=(-0.3, 0.0, -0.01, 0.0, 0.005, 0.3, 0.005, 0.05, -0.95)
        )


def test_reversed_bounds_are_rejected():
    with pytest.raises(ValueError):
        HestonSamplingBounds(
            lower=(-0.3, 0.05, -0.01, 0.0, 0.005, 0.3, 0.005, 0.05, -0.95),
            upper=(0.3, 0.01, 0.10, 0.08, 0.16, 5.0, 0.16, 1.0, 0.95),
        )


def test_normalization_rejects_out_of_bounds_values():
    samples = sample_heston_inputs(16, seed=30)
    samples[0, 0] = 1.0

    with pytest.raises(ValueError):
        normalize_heston_features(samples)


def test_normalization_rejects_nonpositive_log_feature():
    samples = sample_heston_inputs(16, seed=31)
    samples[0, 4] = 0.0

    with pytest.raises(ValueError):
        normalize_heston_features(samples)


def test_normalization_rejects_wrong_shape():
    with pytest.raises(ValueError):
        normalize_heston_features(np.ones(9))


def test_normalization_rejects_nonfinite_values():
    samples = sample_heston_inputs(16, seed=32)
    samples[0, 0] = np.nan

    with pytest.raises(ValueError):
        normalize_heston_features(samples)


def test_denormalization_rejects_values_outside_unit_interval():
    normalized = np.zeros((4, FEATURE_COUNT))
    normalized[0, 0] = 1.5

    with pytest.raises(ValueError):
        denormalize_heston_features(normalized)


def test_feller_mask_returns_boolean_array():
    samples = sample_heston_inputs(128, seed=40)
    mask = feller_condition_mask(samples)

    assert mask.shape == (128,)
    assert mask.dtype == np.bool_


def test_feller_mask_matches_condition():
    samples = np.array(
        [
            [-0.1, 1.0, 0.03, 0.0, 0.04, 2.0, 0.04, 0.2, -0.5],
            [0.1, 1.0, 0.03, 0.0, 0.04, 0.5, 0.02, 0.5, -0.5],
        ],
        dtype=np.float64,
    )

    mask = feller_condition_mask(samples)
    np.testing.assert_array_equal(mask, np.array([True, False]))


def test_split_shapes():
    splits = generate_heston_input_splits(
        train_samples=1024,
        validation_samples=256,
        test_samples=256,
    )

    assert splits.train.shape == (1024, FEATURE_COUNT)
    assert splits.validation.shape == (256, FEATURE_COUNT)
    assert splits.test.shape == (256, FEATURE_COUNT)


def test_split_generation_is_reproducible():
    first = generate_heston_input_splits(
        train_samples=256,
        validation_samples=128,
        test_samples=128,
        seed=50,
    )
    second = generate_heston_input_splits(
        train_samples=256,
        validation_samples=128,
        test_samples=128,
        seed=50,
    )

    np.testing.assert_array_equal(first.train, second.train)
    np.testing.assert_array_equal(first.validation, second.validation)
    np.testing.assert_array_equal(first.test, second.test)


def test_splits_use_distinct_scrambled_sequences():
    splits = generate_heston_input_splits(
        train_samples=256,
        validation_samples=256,
        test_samples=256,
        seed=60,
    )

    assert not np.array_equal(splits.train, splits.validation)
    assert not np.array_equal(splits.train, splits.test)
    assert not np.array_equal(splits.validation, splits.test)


def test_split_sizes_must_be_powers_of_two():
    with pytest.raises(ValueError):
        generate_heston_input_splits(
            train_samples=100,
            validation_samples=32,
            test_samples=32,
        )


def test_split_seed_must_leave_room_for_three_sequences():
    with pytest.raises(ValueError):
        generate_heston_input_splits(
            train_samples=8,
            validation_samples=8,
            test_samples=8,
            seed=np.iinfo(np.uint32).max,
        )


def test_feller_condition_does_not_filter_samples():
    samples = sample_heston_inputs(512, seed=70)
    mask = feller_condition_mask(samples)

    assert samples.shape[0] == 512
    assert mask.shape[0] == 512
    assert np.any(mask)
    assert np.any(~mask)
