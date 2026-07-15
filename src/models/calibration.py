"""Confidence calibration: temperature scaling fit on the validation set.

Following standard practice (Guo et al., 2017), we fit a single scalar
temperature ``T`` on validation logits by minimizing NLL, then apply it at
inference time as ``softmax(logits / T)``. Fit strictly on validation data;
the test set is only ever used afterwards, once, to report final numbers —
matching the split introduced in ``src/data/loader.py``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass
class CalibrationResult:
    temperature: float
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    nll_before: float
    nll_after: float
    reliability_bins_before: list[dict]
    reliability_bins_after: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _logits_from_probs(probs: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Approximate logits from a softmax output (up to an additive constant,
    which cancels out under temperature scaling)."""
    clipped = np.clip(probs, eps, 1 - eps)
    return np.log(clipped)


def _nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    n = len(y_true)
    return float(-np.log(np.clip(probs[np.arange(n), y_true], 1e-12, 1.0)).mean())


def _brier(probs: np.ndarray, y_true: np.ndarray, num_classes: int) -> float:
    one_hot = np.eye(num_classes)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15
) -> tuple[float, list[dict]]:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == y_true).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (
            (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        )
        count = int(mask.sum())
        if count == 0:
            bins.append(
                {
                    "bin_lo": float(lo),
                    "bin_hi": float(hi),
                    "count": 0,
                    "avg_confidence": None,
                    "accuracy": None,
                }
            )
            continue
        avg_conf = float(confidences[mask].mean())
        acc = float(correct[mask].mean())
        ece += (count / n) * abs(avg_conf - acc)
        bins.append(
            {
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "count": count,
                "avg_confidence": avg_conf,
                "accuracy": acc,
            }
        )
    return float(ece), bins


def fit_temperature(val_probs: np.ndarray, y_val: np.ndarray) -> float:
    """Fit a scalar temperature on validation softmax outputs by minimizing NLL."""
    logits = _logits_from_probs(val_probs)

    def nll_for_temperature(t: float) -> float:
        t = max(t, 1e-3)
        scaled = _softmax(logits / t)
        return _nll(scaled, y_val)

    result = minimize_scalar(nll_for_temperature, bounds=(0.05, 10.0), method="bounded")
    return float(result.x)


def calibrate_model(val_probs: np.ndarray, y_val: np.ndarray, num_classes: int = 10) -> CalibrationResult:
    """Fit temperature scaling on validation probabilities and report before/after metrics."""
    temperature = fit_temperature(val_probs, y_val)
    logits = _logits_from_probs(val_probs)
    calibrated_probs = _softmax(logits / temperature)

    ece_before, bins_before = expected_calibration_error(val_probs, y_val)
    ece_after, bins_after = expected_calibration_error(calibrated_probs, y_val)

    return CalibrationResult(
        temperature=temperature,
        ece_before=ece_before,
        ece_after=ece_after,
        brier_before=_brier(val_probs, y_val, num_classes),
        brier_after=_brier(calibrated_probs, y_val, num_classes),
        nll_before=_nll(val_probs, y_val),
        nll_after=_nll(calibrated_probs, y_val),
        reliability_bins_before=bins_before,
        reliability_bins_after=bins_after,
    )


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply a previously-fit temperature to new (raw softmax) probabilities."""
    logits = _logits_from_probs(probs)
    return _softmax(logits / temperature)
