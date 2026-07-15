"""Uncertainty and OOD heuristic tests."""

from __future__ import annotations

import numpy as np

from src.models.uncertainty import assess_uncertainty, confidence_margin, predictive_entropy, top_k_spread


def test_entropy_zero_for_certain_prediction():
    probs = np.array([1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert predictive_entropy(probs) < 1e-6


def test_entropy_maximal_for_uniform_prediction():
    probs = np.full(10, 0.1)
    assert abs(predictive_entropy(probs) - np.log(10)) < 1e-6


def test_confidence_margin():
    probs = np.array([0.6, 0.3, 0.1])
    assert abs(confidence_margin(probs) - 0.3) < 1e-9


def test_top_k_spread():
    probs = np.array([0.5, 0.3, 0.2])
    assert abs(top_k_spread(probs, k=3) - 0.3) < 1e-9


def test_confident_prediction_categorized_as_confident():
    probs = np.zeros(10)
    probs[3] = 0.98
    probs[7] = 0.02
    report = assess_uncertainty(probs)
    assert report.category == "confident"
    assert report.ood_status == "likely_in_distribution"


def test_low_confidence_handling():
    probs = np.full(10, 0.1)  # maximally uncertain
    report = assess_uncertainty(probs)
    assert report.category == "low_confidence"


def test_ood_heuristic_flags_uniform_distribution():
    probs = np.full(10, 0.1)
    report = assess_uncertainty(probs)
    assert report.ood_status in ("uncertain", "possibly_out_of_distribution")


def test_ood_status_never_claims_certainty_in_labels():
    from src.constants import OOD_LABELS

    assert "definitely_not_a_digit" not in OOD_LABELS
    assert all("possibly" in lbl or "likely" in lbl or "uncertain" in lbl for lbl in OOD_LABELS)
