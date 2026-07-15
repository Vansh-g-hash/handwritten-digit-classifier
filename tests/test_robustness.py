"""Robustness transformation tests: shape preservation and determinism."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.robustness import TRANSFORM_DESCRIPTIONS, TRANSFORMS


@pytest.fixture
def sample_input():
    img = np.zeros((28, 28, 1), dtype="float32")
    img[8:20, 8:20, 0] = 1.0
    return img


@pytest.mark.parametrize("name", list(TRANSFORMS.keys()))
def test_transform_preserves_shape_and_range(name, sample_input):
    fn = TRANSFORMS[name]
    out = fn(sample_input, 0.5, seed=0)
    assert out.shape == sample_input.shape
    assert out.dtype == np.float32 or out.dtype == np.float64
    assert out.min() >= -1e-5
    assert out.max() <= 1.0 + 1e-5


@pytest.mark.parametrize("name", list(TRANSFORMS.keys()))
def test_transform_is_deterministic(name, sample_input):
    fn = TRANSFORMS[name]
    out1 = fn(sample_input, 0.5, seed=42)
    out2 = fn(sample_input, 0.5, seed=42)
    np.testing.assert_allclose(out1, out2)


def test_severity_zero_is_near_identity_for_rotation(sample_input):
    from src.models.robustness import rotate

    out = rotate(sample_input, 0.0, seed=0)
    np.testing.assert_allclose(out, sample_input, atol=1e-5)


def test_all_transforms_have_descriptions():
    assert set(TRANSFORMS.keys()) == set(TRANSFORM_DESCRIPTIONS.keys())


def test_inversion_transform_flips_polarity(sample_input):
    from src.models.robustness import invert

    out = invert(sample_input, severity=1.0)
    np.testing.assert_allclose(out, 1.0 - sample_input)
