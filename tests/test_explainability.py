"""Explainability method tests: output shape and numeric validity."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.explainability import (
    ExplainabilityError,
    grad_cam,
    integrated_gradients,
    occlusion_sensitivity,
    vanilla_saliency,
)


@pytest.fixture
def sample_input():
    rng = np.random.default_rng(0)
    return rng.random((28, 28, 1)).astype("float32")


def test_grad_cam_output_shape_and_range(tiny_model, sample_input):
    heatmap = grad_cam(tiny_model, sample_input, class_index=0)
    assert heatmap.shape == (28, 28)
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0 + 1e-5
    assert np.isfinite(heatmap).all()


def test_grad_cam_no_conv_layer_raises():
    from tensorflow import keras

    inputs = keras.Input(shape=(28, 28, 1))
    x = keras.layers.Flatten()(inputs)
    x = keras.layers.Dense(10, activation="softmax")(x)
    dense_only_model = keras.Model(inputs, x)
    with pytest.raises(ExplainabilityError):
        grad_cam(dense_only_model, np.zeros((28, 28, 1), dtype="float32"), class_index=0)


def test_saliency_map_output_shape(tiny_model, sample_input):
    saliency = vanilla_saliency(tiny_model, sample_input, class_index=0)
    assert saliency.shape == (28, 28)
    assert np.isfinite(saliency).all()
    assert saliency.min() >= 0.0


def test_integrated_gradients_output_shape(tiny_model, sample_input):
    attribution = integrated_gradients(tiny_model, sample_input, class_index=0, steps=5)
    assert attribution.shape == (28, 28)
    assert np.isfinite(attribution).all()


def test_occlusion_sensitivity_output_shape(tiny_model, sample_input):
    heatmap = occlusion_sensitivity(tiny_model, sample_input, class_index=0, patch_size=7, stride=7)
    assert heatmap.shape == (28, 28)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() >= 0.0
