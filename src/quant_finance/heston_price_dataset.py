"""Generate a resumable synthetic Heston reference-price dataset."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from quant_finance.heston import heston_call_batch
from quant_finance.heston_dataset import (
    FEATURE_NAMES,
    HestonSamplingBounds,
    generate_heston_input_splits,
)


DEFAULT_INTEGRATION_STEPS = 320_000
DEFAULT_INTEGRATION_UPPER = 4_000.0
DEFAULT_CHUNK_SIZE = 256
DEFAULT_OUTPUT_PATH = Path("data/heston_reference.npz")
DEFAULT_CHUNK_DIRECTORY = Path("data/heston_reference_chunks")


def _atomic_savez(path: Path, **arrays: Any) -> None:
    """Write a compressed NumPy archive atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".npz",
            prefix=f".{path.name}.",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.savez_compressed(temporary_file, **arrays)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON metadata atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".json",
            prefix=f".{path.name}.",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2, sort_keys=True)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _configuration_id(configuration: dict[str, Any]) -> str:
    """Return a stable fingerprint of the generation configuration."""
    encoded = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def _validate_prices(features: np.ndarray, prices: np.ndarray) -> None:
    """Check finite prices and broad European-call no-arbitrage bounds.

    The feature matrix uses log(S/K) with K=1, so the returned prices
    are normalized call prices C/K.
    """
    if prices.shape != (features.shape[0],):
        raise ValueError(
            f"Expected {features.shape[0]} prices, got shape {prices.shape}."
        )

    if not np.all(np.isfinite(prices)):
        raise ValueError("Reference prices contain non-finite values.")

    log_moneyness = features[:, 0]
    maturity = features[:, 1]
    rate = features[:, 2]
    dividend_yield = features[:, 3]

    spot = np.exp(log_moneyness)

    discounted_spot = spot * np.exp(-dividend_yield * maturity)
    discounted_strike = np.exp(-rate * maturity)

    lower_bound = np.maximum(discounted_spot - discounted_strike, 0.0)
    upper_bound = discounted_spot

    tolerance = 1.0e-8

    if np.any(prices < lower_bound - tolerance):
        index = int(np.argmin(prices - lower_bound))
        raise ValueError(
            "Reference call price violates its lower bound at "
            f"sample {index}: price={prices[index]:.16g}, "
            f"lower_bound={lower_bound[index]:.16g}."
        )

    if np.any(prices > upper_bound + tolerance):
        index = int(np.argmax(prices - upper_bound))
        raise ValueError(
            "Reference call price violates its upper bound at "
            f"sample {index}: price={prices[index]:.16g}, "
            f"upper_bound={upper_bound[index]:.16g}."
        )


def _chunk_path(
    chunk_directory: Path,
    split_name: str,
    chunk_index: int,
) -> Path:
    return chunk_directory / f"{split_name}_{chunk_index:06d}.npz"


def _load_existing_chunk(
    path: Path,
    expected_features: np.ndarray,
    configuration_id: str,
) -> np.ndarray:
    """Load a checkpoint and verify that it belongs to this exact chunk."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            stored_configuration_id = str(archive["configuration_id"].item())
            stored_features = archive["features"]
            stored_prices = archive["prices"]

    except Exception as error:
        raise RuntimeError(
            f"Cannot read checkpoint {path}. "
            "Preserve it for inspection or remove it before restarting."
        ) from error

    if stored_configuration_id != configuration_id:
        raise RuntimeError(
            f"Checkpoint configuration mismatch: {path}. "
            "Use a separate checkpoint directory or remove the old one."
        )

    if not np.array_equal(stored_features, expected_features):
        raise RuntimeError(
            f"Checkpoint input mismatch: {path}. "
            "The stored samples do not match the current Sobol samples."
        )

    if stored_prices.shape != (len(expected_features),):
        raise RuntimeError(f"Invalid price-array shape in {path}.")

    if not np.all(np.isfinite(stored_prices)):
        raise RuntimeError(f"Non-finite prices found in checkpoint {path}.")

    _validate_prices(expected_features, stored_prices)

    return np.asarray(stored_prices, dtype=np.float64)


def _generate_split(
    split_name: str,
    features: np.ndarray,
    chunk_directory: Path,
    configuration_id: str,
    chunk_size: int,
    integration_steps: int,
    integration_upper: float,
) -> tuple[np.ndarray, int, int]:
    """Generate or resume all reference prices for one data split."""
    prices = np.empty(len(features), dtype=np.float64)

    total_chunks = (len(features) + chunk_size - 1) // chunk_size
    generated_chunks = 0
    reused_chunks = 0

    print(
        f"\n[{split_name}] {len(features):,} samples, "
        f"{total_chunks:,} chunks",
        flush=True,
    )

    for chunk_index, start in enumerate(range(0, len(features), chunk_size)):
        stop = min(start + chunk_size, len(features))
        chunk_features = np.ascontiguousarray(features[start:stop])

        path = _chunk_path(chunk_directory, split_name, chunk_index)

        if path.exists():
            chunk_prices = _load_existing_chunk(
                path,
                chunk_features,
                configuration_id,
            )
            reused_chunks += 1
            status = "reused"

        else:
            chunk_prices = heston_call_batch(
                chunk_features,
                integration_steps=integration_steps,
                integration_upper=integration_upper,
            )

            chunk_prices = np.asarray(chunk_prices, dtype=np.float64)
            _validate_prices(chunk_features, chunk_prices)

            _atomic_savez(
                path,
                configuration_id=np.asarray(configuration_id),
                features=chunk_features,
                prices=chunk_prices,
            )

            generated_chunks += 1
            status = "generated"

        prices[start:stop] = chunk_prices

        completed = chunk_index + 1
        if completed == 1 or completed % 10 == 0 or completed == total_chunks:
            print(
                f"  {completed:>4}/{total_chunks} chunks "
                f"({stop:,}/{len(features):,} samples): {status}",
                flush=True,
            )

    return prices, generated_chunks, reused_chunks


def generate_heston_price_dataset(
    *,
    train_samples: int = 65_536,
    validation_samples: int = 8_192,
    test_samples: int = 8_192,
    seed: int = 12_345,
    integration_steps: int = DEFAULT_INTEGRATION_STEPS,
    integration_upper: float = DEFAULT_INTEGRATION_UPPER,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    chunk_directory: str | Path = DEFAULT_CHUNK_DIRECTORY,
    bounds: HestonSamplingBounds | None = None,
) -> dict[str, Any]:
    """Generate a complete Heston reference-price dataset.

    The operation is resumable: successfully written chunks are retained
    and reused when this function is called again with the same settings.

    The final NPZ contains:
        train_inputs, train_prices
        validation_inputs, validation_prices
        test_inputs, test_prices

    Inputs are physical feature values, not normalized neural-network inputs.
    Prices are normalized call prices C/K, with K=1.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if integration_steps <= 0:
        raise ValueError("integration_steps must be positive.")

    if not np.isfinite(integration_upper) or integration_upper <= 0.0:
        raise ValueError("integration_upper must be finite and positive.")

    if min(train_samples, validation_samples, test_samples) <= 0:
        raise ValueError("All split sizes must be positive.")

    output_path = Path(output_path)
    chunk_directory = Path(chunk_directory)

    selected_bounds = bounds if bounds is not None else HestonSamplingBounds()

    if not is_dataclass(selected_bounds):
        raise TypeError("bounds must be a HestonSamplingBounds dataclass.")

    configuration = {
        "dataset_version": 1,
        "feature_names": list(FEATURE_NAMES),
        "train_samples": train_samples,
        "validation_samples": validation_samples,
        "test_samples": test_samples,
        "seed": seed,
        "bounds": asdict(selected_bounds),
        "integration_steps": integration_steps,
        "integration_upper": integration_upper,
        "chunk_size": chunk_size,
        "price_definition": "European Heston call price C/K with K=1",
    }

    configuration_id = _configuration_id(configuration)

    print("===== HESTON REFERENCE DATASET GENERATION =====")
    print(f"Configuration ID: {configuration_id}")
    print(f"Integration steps: {integration_steps:,}")
    print(f"Integration upper limit: {integration_upper:g}")
    print(f"Chunk size: {chunk_size}")
    print(f"Output: {output_path}")
    print(f"Checkpoints: {chunk_directory}")
    print(f"OpenMP threads: {os.environ.get('OMP_NUM_THREADS', 'not specified')}")
    print("Generating deterministic Sobol input splits...", flush=True)

    splits = generate_heston_input_splits(
        train_samples=train_samples,
        validation_samples=validation_samples,
        test_samples=test_samples,
        seed=seed,
        bounds=selected_bounds,
    )

    chunk_directory.mkdir(parents=True, exist_ok=True)

    split_inputs = {
        "train": splits.train,
        "validation": splits.validation,
        "test": splits.test,
    }

    split_prices: dict[str, np.ndarray] = {}
    generated_chunks = 0
    reused_chunks = 0

    for split_name, features in split_inputs.items():
        prices, generated, reused = _generate_split(
            split_name=split_name,
            features=features,
            chunk_directory=chunk_directory,
            configuration_id=configuration_id,
            chunk_size=chunk_size,
            integration_steps=integration_steps,
            integration_upper=integration_upper,
        )

        split_prices[split_name] = prices
        generated_chunks += generated
        reused_chunks += reused

    # Final validation over the complete splits.
    for split_name, features in split_inputs.items():
        _validate_prices(features, split_prices[split_name])

    # The final dataset is written only after every split has passed validation.
    _atomic_savez(
        output_path,
        train_inputs=split_inputs["train"],
        train_prices=split_prices["train"],
        validation_inputs=split_inputs["validation"],
        validation_prices=split_prices["validation"],
        test_inputs=split_inputs["test"],
        test_prices=split_prices["test"],
    )

    metadata = {
        **configuration,
        "configuration_id": configuration_id,
        "total_samples": sum(len(values) for values in split_inputs.values()),
        "generated_chunks_this_run": generated_chunks,
        "reused_chunks_this_run": reused_chunks,
        "price_units": "C/K",
        "strike": 1.0,
        "input_feature_order": list(FEATURE_NAMES),
        "output_file": str(output_path),
    }

    metadata_path = output_path.with_suffix(".json")
    _atomic_write_json(metadata_path, metadata)

    all_prices = np.concatenate(list(split_prices.values()))

    result = {
        "output_path": str(output_path),
        "metadata_path": str(metadata_path),
        "chunk_directory": str(chunk_directory),
        "configuration_id": configuration_id,
        "total_samples": len(all_prices),
        "generated_chunks": generated_chunks,
        "reused_chunks": reused_chunks,
        "price_min": float(np.min(all_prices)),
        "price_max": float(np.max(all_prices)),
        "price_mean": float(np.mean(all_prices)),
    }

    print("\n===== DATASET GENERATION COMPLETE =====")
    print(f"Total samples: {result['total_samples']:,}")
    print(f"New chunks generated: {generated_chunks}")
    print(f"Existing chunks reused: {reused_chunks}")
    print(f"Price range: [{result['price_min']:.10g}, {result['price_max']:.10g}]")
    print(f"Mean price: {result['price_mean']:.10g}")
    print(f"Dataset: {output_path}")
    print(f"Metadata: {metadata_path}")

    return result
