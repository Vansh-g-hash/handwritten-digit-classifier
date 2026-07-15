"""Data augmentation tests: shape preservation, determinism, training-only usage."""

from __future__ import annotations

import numpy as np

from src.data.augmentation import augment_batch_numpy, build_augmentation_layer


def test_augmentation_preserves_shape_and_range():
    rng = np.random.default_rng(0)
    batch = rng.random((8, 28, 28, 1)).astype("float32")
    augmented = augment_batch_numpy(batch, seed=42)
    assert augmented.shape == batch.shape
    assert augmented.min() >= 0.0
    assert augmented.max() <= 1.0


def test_augmentation_is_deterministic_with_fixed_seed():
    rng = np.random.default_rng(0)
    batch = rng.random((4, 28, 28, 1)).astype("float32")
    out1 = augment_batch_numpy(batch, seed=123)
    out2 = augment_batch_numpy(batch, seed=123)
    np.testing.assert_allclose(out1, out2)


def test_augmentation_layer_builds_without_flips():
    layer = build_augmentation_layer()
    layer_types = [type(sub_layer).__name__ for sub_layer in layer.layers]
    assert not any("Flip" in name for name in layer_types)


def test_augmentation_changes_input_on_average():
    batch = np.ones((4, 28, 28, 1), dtype="float32") * 0.5
    batch[:, 10:18, 10:18, :] = 1.0  # a synthetic "stroke" block
    augmented = augment_batch_numpy(batch, seed=7)
    # Geometric augmentation should move or reshape the stroke at least somewhat.
    assert not np.array_equal(augmented, batch)
