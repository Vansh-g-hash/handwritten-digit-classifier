"""Pydantic schemas shared between the FastAPI service and internal services.

Keeping these in one place means the Streamlit app, the API, and the CLI all
describe a "prediction" the same way instead of drifting into three
incompatible shapes.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class TopKPrediction(BaseModel):
    class_name: str
    raw_probability: float
    calibrated_probability: float


class UncertaintyInfo(BaseModel):
    entropy: float
    margin: float
    category: str  # one of src.constants.UNCERTAINTY_LABELS
    ood_status: str  # one of src.constants.OOD_LABELS
    ood_signals: dict[str, float] = Field(default_factory=dict)


class PredictionResult(BaseModel):
    predicted_class: str
    raw_probability: float
    calibrated_probability: float
    top_k: list[TopKPrediction]
    raw_probabilities: list[float]
    calibrated_probabilities: list[float]
    uncertainty: UncertaintyInfo
    preprocessing_warnings: list[str] = Field(default_factory=list)
    model_version: str
    inference_ms: float
    preprocessing_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    model_version: str
    architecture: str
    input_shape: list[int]
    output_classes: list[str]
    test_accuracy: float | None = None
    macro_f1: float | None = None
    calibration_error: float | None = None
    training_date: str | None = None
    parameter_count: int | None = None


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None
