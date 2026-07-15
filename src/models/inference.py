"""Single- and batch-image inference, tying together preprocessing,
the loaded model, calibration, and uncertainty assessment.

This is the one place that turns a "model input" array into a
:class:`~src.schemas.PredictionResult`. The Streamlit pages, the FastAPI
service, and the CLI all call through here so behaviour cannot drift
between the three surfaces.
"""

from __future__ import annotations

import time

import numpy as np
from tensorflow import keras

from src.constants import CLASS_NAMES
from src.models.calibration import apply_temperature
from src.models.uncertainty import assess_uncertainty
from src.schemas import PredictionResult, TopKPrediction, UncertaintyInfo
from src.utils.image_utils import QualityDiagnostics


def predict_single(
    model: keras.Model,
    model_input: np.ndarray,
    *,
    temperature: float,
    model_version: str,
    top_k: int = 3,
    preprocessing_ms: float = 0.0,
    preprocessing_warnings: list[str] | None = None,
    quality: QualityDiagnostics | None = None,
    foreground_ratio: float | None = None,
) -> PredictionResult:
    """Run inference on a single (28, 28, 1) float32 array in [0, 1]."""
    batch = model_input[np.newaxis, ...]

    t0 = time.perf_counter()
    raw_probs = model.predict(batch, verbose=0)[0]
    inference_ms = (time.perf_counter() - t0) * 1000.0

    calibrated_probs = apply_temperature(raw_probs[np.newaxis, :], temperature)[0]

    order = np.argsort(calibrated_probs)[::-1]
    top_k_list = [
        TopKPrediction(
            class_name=CLASS_NAMES[i],
            raw_probability=float(raw_probs[i]),
            calibrated_probability=float(calibrated_probs[i]),
        )
        for i in order[:top_k]
    ]

    uncertainty_report = assess_uncertainty(
        calibrated_probs, quality=quality, foreground_ratio=foreground_ratio
    )

    predicted_idx = int(order[0])
    return PredictionResult(
        predicted_class=CLASS_NAMES[predicted_idx],
        raw_probability=float(raw_probs[predicted_idx]),
        calibrated_probability=float(calibrated_probs[predicted_idx]),
        top_k=top_k_list,
        raw_probabilities=[float(v) for v in raw_probs],
        calibrated_probabilities=[float(v) for v in calibrated_probs],
        uncertainty=UncertaintyInfo(
            entropy=uncertainty_report.entropy,
            margin=uncertainty_report.margin,
            category=uncertainty_report.category,
            ood_status=uncertainty_report.ood_status,
            ood_signals=uncertainty_report.ood_signals,
        ),
        preprocessing_warnings=preprocessing_warnings or [],
        model_version=model_version,
        inference_ms=inference_ms,
        preprocessing_ms=preprocessing_ms,
    )


def predict_batch(
    model: keras.Model,
    model_inputs: np.ndarray,
    *,
    temperature: float,
    model_version: str,
    top_k: int = 3,
) -> list[PredictionResult]:
    """Vectorized batch inference — one forward pass for the whole batch."""
    t0 = time.perf_counter()
    raw_probs_batch = model.predict(model_inputs, verbose=0)
    inference_ms_total = (time.perf_counter() - t0) * 1000.0
    per_image_ms = inference_ms_total / max(1, len(model_inputs))

    calibrated_batch = apply_temperature(raw_probs_batch, temperature)

    results = []
    for raw_probs, calibrated_probs in zip(raw_probs_batch, calibrated_batch, strict=False):
        order = np.argsort(calibrated_probs)[::-1]
        top_k_list = [
            TopKPrediction(
                class_name=CLASS_NAMES[i],
                raw_probability=float(raw_probs[i]),
                calibrated_probability=float(calibrated_probs[i]),
            )
            for i in order[:top_k]
        ]
        uncertainty_report = assess_uncertainty(calibrated_probs)
        predicted_idx = int(order[0])
        results.append(
            PredictionResult(
                predicted_class=CLASS_NAMES[predicted_idx],
                raw_probability=float(raw_probs[predicted_idx]),
                calibrated_probability=float(calibrated_probs[predicted_idx]),
                top_k=top_k_list,
                raw_probabilities=[float(v) for v in raw_probs],
                calibrated_probabilities=[float(v) for v in calibrated_probs],
                uncertainty=UncertaintyInfo(
                    entropy=uncertainty_report.entropy,
                    margin=uncertainty_report.margin,
                    category=uncertainty_report.category,
                    ood_status=uncertainty_report.ood_status,
                    ood_signals=uncertainty_report.ood_signals,
                ),
                model_version=model_version,
                inference_ms=per_image_ms,
                preprocessing_ms=0.0,
            )
        )
    return results
