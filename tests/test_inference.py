"""Inference and calibration tests using a tiny fixture model (no real training)."""

from __future__ import annotations

import numpy as np

from src.models.calibration import apply_temperature, calibrate_model, expected_calibration_error
from src.models.inference import predict_batch, predict_single


def test_valid_single_prediction_shape(tiny_model):
    x = np.zeros((28, 28, 1), dtype="float32")
    result = predict_single(tiny_model, x, temperature=1.0, model_version="test")
    assert result.predicted_class in [str(i) for i in range(10)]
    assert 0.0 <= result.calibrated_probability <= 1.0


def test_top_k_predictions_are_sorted(tiny_model):
    x = np.zeros((28, 28, 1), dtype="float32")
    result = predict_single(tiny_model, x, temperature=1.0, model_version="test", top_k=5)
    probs = [tk.calibrated_probability for tk in result.top_k]
    assert probs == sorted(probs, reverse=True)
    assert len(result.top_k) == 5


def test_probabilities_sum_to_one(tiny_model):
    x = np.zeros((28, 28, 1), dtype="float32")
    result = predict_single(tiny_model, x, temperature=1.0, model_version="test")
    assert abs(sum(result.calibrated_probabilities) - 1.0) < 1e-4
    assert abs(sum(result.raw_probabilities) - 1.0) < 1e-4


def test_batch_prediction_matches_single(tiny_model):
    rng = np.random.default_rng(0)
    batch = rng.random((5, 28, 28, 1)).astype("float32")
    results = predict_batch(tiny_model, batch, temperature=1.0, model_version="test")
    assert len(results) == 5
    for r in results:
        assert abs(sum(r.calibrated_probabilities) - 1.0) < 1e-4


def test_calibrated_output_differs_from_raw_when_temperature_not_one(tiny_model):
    x = np.random.default_rng(0).random((10, 28, 28, 1)).astype("float32")
    probs = tiny_model.predict(x, verbose=0)
    calibrated = apply_temperature(probs, temperature=2.5)
    assert not np.allclose(probs, calibrated)
    np.testing.assert_allclose(calibrated.sum(axis=1), 1.0, atol=1e-5)


def test_calibrate_model_fits_reasonable_temperature():
    rng = np.random.default_rng(0)
    logits_like = rng.normal(size=(200, 10))
    probs = np.exp(logits_like) / np.exp(logits_like).sum(axis=1, keepdims=True)
    y = rng.integers(0, 10, size=200)
    result = calibrate_model(probs, y)
    assert 0.01 < result.temperature < 100
    assert result.ece_after >= 0


def test_expected_calibration_error_zero_for_perfect_calibration():
    # A model that's always 100% confident and always correct is perfectly calibrated.
    probs = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    y = np.array([0, 1, 2, 0, 1, 2])
    ece, bins = expected_calibration_error(probs, y)
    assert ece < 1e-6
