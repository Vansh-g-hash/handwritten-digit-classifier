"""DigitVision Lab FastAPI service.

Reuses exactly the same preprocessing/inference services as the Streamlit
app and the CLI (``src/services/prediction_service.py``) — no prediction
logic is duplicated here. Run with:

    uvicorn api.main:app --reload

Endpoints are versioned under ``/api/v1``. See README.md for example
``curl`` commands.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.config import CONFIG
from src.constants import APP_NAME, APP_VERSION
from src.models.registry import ArtifactError, load_active_model
from src.schemas import ErrorResponse, HealthResponse, ModelInfoResponse, PredictionResult
from src.services.prediction_service import PredictionService
from src.utils.image_utils import MAX_UPLOAD_BYTES
from src.utils.logging import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)

_state: dict[str, PredictionService | None] = {"service": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        loaded = load_active_model()
        _state["service"] = PredictionService(loaded)
        logger.info("API startup: model loaded (version=%s)", loaded.metadata.get("model_version"))
    except ArtifactError as exc:
        logger.error("API startup failed: %s", exc)
        _state["service"] = None
    yield
    _state.clear()


app = FastAPI(
    title=f"{APP_NAME} API",
    version=APP_VERSION,
    description="Digit-recognition inference API. Reuses the same preprocessing and model as the "
    "Streamlit app. See docs/DEPLOYMENT.md for operational guidance.",
    lifespan=lifespan,
)

# Restrictive CORS defaults: only the local Streamlit dev origin by default.
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(CONFIG.api.cors_allow_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())[:12]
    response = await call_next(request)
    response.headers[CONFIG.api.request_id_header] = request_id
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    # Never leak a raw traceback to the client; log it server-side with a
    # correlation id the client can reference when reporting problems.
    request_id = str(uuid.uuid4())[:12]
    logger.error("Unhandled error [%s] on %s: %s", request_id, request.url.path, type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="internal_error", detail="An unexpected error occurred.", request_id=request_id
        ).model_dump(),
    )


def _require_service() -> PredictionService:
    service = _state.get("service")
    if service is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. See server logs.")
    return service


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail=f"File exceeds the {MAX_UPLOAD_BYTES / 1e6:.0f} MB limit."
        )
    return data


@app.get("/api/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    service = _state.get("service")
    return HealthResponse(
        status="ok" if service else "degraded",
        model_loaded=service is not None,
        model_version=service.model_version if service else "unavailable",
    )


@app.get("/api/v1/model-info", response_model=ModelInfoResponse)
async def model_info() -> ModelInfoResponse:
    service = _require_service()
    meta = service.loaded_model.metadata
    metrics = service.loaded_model.metrics
    calibration = service.loaded_model.calibration
    return ModelInfoResponse(
        model_version=meta.get("model_version", "unknown"),
        architecture=meta.get("architecture", "unknown"),
        input_shape=meta.get("input_shape", [28, 28, 1]),
        output_classes=service.loaded_model.class_names,
        test_accuracy=metrics.get("accuracy"),
        macro_f1=metrics.get("macro_f1"),
        calibration_error=calibration.get("ece_after"),
        training_date=meta.get("training_date"),
        parameter_count=meta.get("parameter_count"),
    )


@app.post("/api/v1/predict", response_model=PredictionResult)
async def predict(file: UploadFile = File(...)) -> PredictionResult:
    service = _require_service()
    data = await _read_upload(file)
    outcome = service.predict_from_bytes(data, file.filename or "upload")
    if not outcome.ok or outcome.prediction is None:
        raise HTTPException(status_code=422, detail="; ".join(outcome.errors or ["Invalid image."]))
    return outcome.prediction


@app.post("/api/v1/predict-batch", response_model=list[PredictionResult])
async def predict_batch(files: list[UploadFile] = File(...)) -> list[PredictionResult]:
    service = _require_service()
    if len(files) > CONFIG.api.max_batch_size:
        raise HTTPException(
            status_code=413, detail=f"Batch exceeds the {CONFIG.api.max_batch_size}-file limit."
        )

    results: list[PredictionResult] = []
    for f in files:
        data = await _read_upload(f)
        outcome = service.predict_from_bytes(data, f.filename or "upload")
        if outcome.ok and outcome.prediction is not None:
            results.append(outcome.prediction)
        else:
            raise HTTPException(
                status_code=422, detail=f"{f.filename}: {'; '.join(outcome.errors or ['invalid image'])}"
            )
    return results


@app.post("/api/v1/explain")
async def explain(file: UploadFile = File(...), method: str = "grad_cam"):
    service = _require_service()
    data = await _read_upload(file)
    from src.data.validator import validate_upload
    from src.models.explainability import (
        ExplainabilityError,
        grad_cam,
        integrated_gradients,
        occlusion_sensitivity,
        vanilla_saliency,
    )

    validation = validate_upload(data, file.filename or "upload")
    if not validation.is_valid or validation.gray is None:
        raise HTTPException(status_code=422, detail="; ".join(validation.errors or ["Invalid image."]))

    pre, prediction = service.predict_from_gray_array(validation.gray)
    if pre.is_blank:
        raise HTTPException(status_code=422, detail="Image appears blank; nothing to explain.")
    assert pre.model_input is not None  # preprocess_digit always populates this on return
    model_input = pre.model_input

    class_index = int(prediction.predicted_class)
    methods = {
        "grad_cam": lambda: grad_cam(service.loaded_model.model, model_input, class_index),
        "saliency": lambda: vanilla_saliency(service.loaded_model.model, model_input, class_index),
        "integrated_gradients": lambda: integrated_gradients(
            service.loaded_model.model, model_input, class_index
        ),
        "occlusion": lambda: occlusion_sensitivity(service.loaded_model.model, model_input, class_index),
    }
    if method not in methods:
        raise HTTPException(status_code=400, detail=f"Unknown method. Choose from: {list(methods.keys())}")

    try:
        heatmap = methods[method]()
    except ExplainabilityError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "predicted_class": prediction.predicted_class,
        "method": method,
        "heatmap": heatmap.tolist(),
    }
