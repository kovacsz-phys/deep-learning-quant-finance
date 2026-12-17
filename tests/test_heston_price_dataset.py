"""Tests for resumable Heston reference-price dataset generation."""

import json

import numpy as np
import pytest

import quant_finance.heston_price_dataset as dataset_module
from quant_finance.heston_price_dataset import generate_heston_price_dataset


def mock_batch_pricer(features, **kwargs):
    """Return deterministic prices strictly inside call-price bounds."""
    spot = np.exp(features[:, 0])
    maturity = features[:, 1]
    rate = features[:, 2]
    dividend = features[:, 3]

    discounted_spot = spot * np.exp(-dividend * maturity)
    discounted_strike = np.exp(-rate * maturity)

    lower = np.maximum(discounted_spot - discounted_strike, 0.0)
    upper = discounted_spot

    return lower + 0.25 * (upper - lower)


@pytest.fixture
def generation_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dataset_module,
        "heston_call_batch",
        mock_batch_pricer,
    )

    return {
        "train_samples": 8,
        "validation_samples": 4,
        "test_samples": 4,
        "seed": 20261216,
        "integration_steps": 100,
        "integration_upper": 200.0,
        "chunk_size": 4,
        "output_path": tmp_path / "heston_test.npz",
        "chunk_directory": tmp_path / "chunks",
    }


def test_generates_dataset_with_expected_arrays(generation_settings):
    result = generate_heston_price_dataset(**generation_settings)

    assert result["total_samples"] == 16
    assert result["generated_chunks"] == 4
    assert result["reused_chunks"] == 0

    with np.load(result["output_path"], allow_pickle=False) as data:
        expected_keys = {
            "train_inputs",
            "train_prices",
            "validation_inputs",
            "validation_prices",
            "test_inputs",
            "test_prices",
        }

        assert set(data.files) == expected_keys

        for split, expected_count in (
            ("train", 8),
            ("validation", 4),
            ("test", 4),
        ):
            inputs = data[f"{split}_inputs"]
            prices = data[f"{split}_prices"]

            assert inputs.shape == (expected_count, 9)
            assert prices.shape == (expected_count,)
            assert inputs.dtype == np.float64
            assert prices.dtype == np.float64
            assert np.all(np.isfinite(inputs))
            assert np.all(np.isfinite(prices))


def test_writes_consistent_metadata(generation_settings):
    result = generate_heston_price_dataset(**generation_settings)

    with open(result["metadata_path"], encoding="utf-8") as file:
        metadata = json.load(file)

    assert metadata["total_samples"] == 16
    assert metadata["seed"] == 20261216
    assert metadata["integration_steps"] == 100
    assert metadata["integration_upper"] == 200.0
    assert metadata["chunk_size"] == 4
    assert metadata["price_units"] == "C/K"
    assert metadata["strike"] == 1.0
    assert metadata["configuration_id"] == result["configuration_id"]


def test_reuses_checkpoints_without_repricing(
    generation_settings,
    monkeypatch,
):
    calls = []
    original_pricer = dataset_module.heston_call_batch

    def counting_pricer(features, **kwargs):
        calls.append(len(features))
        return original_pricer(features, **kwargs)

    monkeypatch.setattr(
        dataset_module,
        "heston_call_batch",
        counting_pricer,
    )

    first = generate_heston_price_dataset(**generation_settings)

    assert first["generated_chunks"] == 4
    assert first["reused_chunks"] == 0
    assert len(calls) == 4

    calls.clear()

    second = generate_heston_price_dataset(**generation_settings)

    assert second["generated_chunks"] == 0
    assert second["reused_chunks"] == 4
    assert calls == []
    assert second["configuration_id"] == first["configuration_id"]


def test_rejects_checkpoint_from_different_configuration(
    generation_settings,
):
    generate_heston_price_dataset(**generation_settings)

    changed_settings = {
        **generation_settings,
        "seed": generation_settings["seed"] + 1,
    }

    with pytest.raises(RuntimeError, match="configuration mismatch"):
        generate_heston_price_dataset(**changed_settings)


def test_rejects_corrupted_checkpoint(generation_settings):
    generate_heston_price_dataset(**generation_settings)

    checkpoint = (
        generation_settings["chunk_directory"] / "train_000000.npz"
    )
    checkpoint.write_bytes(b"not a valid NumPy archive")

    with pytest.raises(RuntimeError, match="Cannot read checkpoint"):
        generate_heston_price_dataset(**generation_settings)


def test_rejects_invalid_generated_prices(
    generation_settings,
    monkeypatch,
):
    def invalid_pricer(features, **kwargs):
        return np.full(len(features), np.nan)

    monkeypatch.setattr(
        dataset_module,
        "heston_call_batch",
        invalid_pricer,
    )

    with pytest.raises(ValueError, match="non-finite"):
        generate_heston_price_dataset(**generation_settings)


@pytest.mark.parametrize(
    ("parameter", "value", "message"),
    [
        ("chunk_size", 0, "chunk_size"),
        ("integration_steps", 0, "integration_steps"),
        ("integration_upper", 0.0, "integration_upper"),
        ("train_samples", 0, "split sizes"),
    ],
)
def test_rejects_invalid_generation_settings(
    generation_settings,
    parameter,
    value,
    message,
):
    settings = {
        **generation_settings,
        parameter: value,
    }

    with pytest.raises(ValueError, match=message):
        generate_heston_price_dataset(**settings)
