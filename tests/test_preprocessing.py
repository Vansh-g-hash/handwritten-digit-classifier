"""Canonical preprocessing pipeline tests."""

from __future__ import annotations

import numpy as np

from src.data.preprocessing import detect_and_fix_inversion, preprocess_digit
from src.data.synthetic import geometric_shape_image


def _dark_on_light_square(size=100, box=(30, 30, 70, 70)):
    img = np.full((size, size), 255, dtype=np.uint8)
    x0, y0, x1, y1 = box
    img[y0:y1, x0:x1] = 0
    return img


def _light_on_dark_square(size=100, box=(30, 30, 70, 70)):
    img = np.zeros((size, size), dtype=np.uint8)
    x0, y0, x1, y1 = box
    img[y0:y1, x0:x1] = 255
    return img


def test_output_shape_and_range():
    result = preprocess_digit(_light_on_dark_square())
    assert result.model_input.shape == (28, 28, 1)
    assert result.model_input.dtype == np.float32
    assert result.model_input.min() >= 0.0
    assert result.model_input.max() <= 1.0


def test_blank_image_detected():
    result = preprocess_digit(np.zeros((80, 80), dtype=np.uint8))
    assert result.is_blank
    assert result.warnings


def test_inverted_digit_gets_corrected():
    dark_on_light = _dark_on_light_square()
    result = preprocess_digit(dark_on_light)
    assert result.was_inverted is True
    # After correction the model input should be bright-stroke-on-dark, like MNIST.
    assert result.model_input.mean() < 0.5


def test_light_on_dark_not_flagged_as_inverted():
    result = preprocess_digit(_light_on_dark_square())
    assert result.was_inverted is False


def test_manual_invert_override():
    img = _light_on_dark_square()
    auto = preprocess_digit(img)
    forced = preprocess_digit(img, manual_invert=True)
    assert auto.was_inverted != forced.was_inverted


def test_low_contrast_digit_processes_without_crashing():
    img = np.full((80, 80), 120, dtype=np.uint8)
    img[30:50, 30:50] = 135  # very low contrast stroke
    result = preprocess_digit(img)
    assert result.model_input.shape == (28, 28, 1)


def test_off_center_digit_gets_centered():
    img = np.zeros((100, 100), dtype=np.uint8)
    img[5:20, 5:20] = 255  # digit crammed in the top-left corner
    result = preprocess_digit(img)
    assert not result.is_blank
    # Centering should shift mass toward the middle of the 28x28 frame.
    ys, xs = np.where(result.model_input[..., 0] > 0.3)
    assert len(xs) > 0
    assert 6 <= xs.mean() <= 22
    assert 6 <= ys.mean() <= 22


def test_tiny_digit_processes_without_crashing():
    img = np.zeros((100, 100), dtype=np.uint8)
    img[48:52, 48:52] = 255  # a 4x4 speck
    result = preprocess_digit(img)
    assert result.model_input.shape == (28, 28, 1)


def test_large_digit_fills_frame_without_stretching_incorrectly():
    img = np.zeros((100, 100), dtype=np.uint8)
    img[2:98, 2:98] = 255
    result = preprocess_digit(img)
    assert not result.is_blank
    assert result.model_input.shape == (28, 28, 1)


def test_noise_image_does_not_crash():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, size=(100, 100), dtype=np.uint8)
    result = preprocess_digit(img)
    assert result.model_input.shape == (28, 28, 1)


def test_aspect_ratio_preserved_for_non_square_digit():
    img = np.zeros((100, 60), dtype=np.uint8)
    img[10:90, 20:40] = 255  # a tall, narrow stroke
    result = preprocess_digit(img)
    cropped = result.stages["cropped"]
    resized = result.stages["resized"]
    original_ratio = cropped.shape[0] / cropped.shape[1]
    resized_ratio = resized.shape[0] / resized.shape[1]
    assert abs(original_ratio - resized_ratio) < 0.15


def test_deterministic_preprocessing():
    img = _light_on_dark_square()
    r1 = preprocess_digit(img)
    r2 = preprocess_digit(img)
    np.testing.assert_array_equal(r1.model_input, r2.model_input)


def test_detect_and_fix_inversion_symmetry():
    img = _dark_on_light_square().astype(np.float32)
    fixed, was_inverted = detect_and_fix_inversion(img)
    assert was_inverted is True
    assert fixed.mean() < img.mean()


def test_geometric_shape_processes_without_crashing():
    img = geometric_shape_image("circle")
    result = preprocess_digit(img)
    assert result.model_input.shape == (28, 28, 1)
