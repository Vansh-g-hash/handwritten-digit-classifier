"""The single orchestration point for turning an image into a prediction.

Streamlit pages, the FastAPI service, and the CLI all call through
:class:`PredictionService` so preprocessing and inference logic is never
duplicated between the three surfaces (a specific requirement of the
project spec).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.preprocessing import PreprocessResult, preprocess_digit
from src.data.validator import ValidationResult, validate_upload
from src.models.inference import predict_single
from src.models.registry import LoadedModel
from src.schemas import PredictionResult
from src.utils.helpers import timer


@dataclass
class FullPredictionOutcome:
    ok: bool
    validation: ValidationResult | None = None
    preprocessing: PreprocessResult | None = None
    prediction: PredictionResult | None = None
    errors: list[str] | None = None


class PredictionService:
    """Wraps a :class:`LoadedModel` with the canonical preprocess -> predict flow."""

    def __init__(self, loaded_model: LoadedModel):
        self.loaded_model = loaded_model

    @property
    def model_version(self) -> str:
        return str(self.loaded_model.metadata.get("model_version", "unknown"))

    @property
    def temperature(self) -> float:
        return float(self.loaded_model.calibration.get("temperature", 1.0))

    def predict_from_gray_array(
        self,
        gray_u8: np.ndarray,
        *,
        manual_invert: bool | None = None,
        manual_threshold: int | None = None,
        deskew: bool = True,
    ) -> tuple[PreprocessResult, PredictionResult]:
        """Run the canonical pipeline on an already-decoded grayscale array."""
        with timer() as t_pre:
            pre = preprocess_digit(
                gray_u8, manual_invert=manual_invert, manual_threshold=manual_threshold, deskew=deskew
            )
        assert pre.model_input is not None  # preprocess_digit always populates this on return
        prediction = predict_single(
            self.loaded_model.model,
            pre.model_input,
            temperature=self.temperature,
            model_version=self.model_version,
            preprocessing_ms=t_pre["elapsed_ms"],
            preprocessing_warnings=pre.warnings,
        )
        return pre, prediction

    def predict_from_bytes(
        self,
        data: bytes,
        filename: str = "upload",
        *,
        manual_invert: bool | None = None,
        manual_threshold: int | None = None,
        deskew: bool = True,
    ) -> FullPredictionOutcome:
        """Validate raw uploaded bytes, preprocess, and predict — never raises."""
        validation = validate_upload(data, filename)
        if not validation.is_valid or validation.gray is None:
            return FullPredictionOutcome(ok=False, validation=validation, errors=validation.errors)

        pre, prediction = self.predict_from_gray_array(
            validation.gray,
            manual_invert=manual_invert,
            manual_threshold=manual_threshold,
            deskew=deskew,
        )
        prediction.preprocessing_warnings = list(validation.warnings) + list(pre.warnings)
        return FullPredictionOutcome(ok=True, validation=validation, preprocessing=pre, prediction=prediction)
