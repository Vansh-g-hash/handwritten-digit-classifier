"""Typed, centralized application configuration.

Every tunable value in the app is declared here and can be overridden with
an environment variable (see ``.env.example``). Nothing outside this module
should read ``os.environ`` directly, and nothing should hardcode a path,
threshold, or limit — that duplication is exactly what made the original
project brittle.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from src.constants import IMAGE_SIZE, NUM_CLASSES
from src.utils import paths


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class UploadConfig:
    max_file_bytes: int = _env_int("DV_MAX_UPLOAD_BYTES", 8 * 1024 * 1024)
    allowed_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    max_batch_files: int = _env_int("DV_MAX_BATCH_FILES", 200)
    max_zip_bytes: int = _env_int("DV_MAX_ZIP_BYTES", 50 * 1024 * 1024)


@dataclass(frozen=True)
class PreprocessingConfig:
    image_size: int = IMAGE_SIZE
    binarize_threshold_method: str = "otsu"  # or "manual"
    manual_threshold: int = 127
    padding_ratio: float = 0.20  # padding added around the crop before resizing
    deskew_enabled: bool = True
    min_foreground_pixels: int = 12


@dataclass(frozen=True)
class ConfidenceConfig:
    low_confidence_threshold: float = _env_float("DV_LOW_CONF_THRESHOLD", 0.55)
    uncertain_margin_threshold: float = _env_float("DV_UNCERTAIN_MARGIN", 0.15)
    ood_max_prob_threshold: float = _env_float("DV_OOD_MAX_PROB", 0.45)
    ood_entropy_threshold: float = _env_float("DV_OOD_ENTROPY", 1.6)

    note: str = (
        "These thresholds are application-level indicators tuned for this "
        "demo, not universal or formally validated standards."
    )


@dataclass(frozen=True)
class CanvasConfig:
    canvas_size: int = 280
    default_stroke_width: int = 18
    default_stroke_color: str = "#FFFFFF"
    default_background_color: str = "#000000"


@dataclass(frozen=True)
class AugmentationConfig:
    rotation_range_deg: float = 12.0
    translate_fraction: float = 0.12
    zoom_range: tuple[float, float] = (0.9, 1.1)
    shear_range_deg: float = 8.0
    contrast_range: tuple[float, float] = (0.8, 1.2)
    noise_std: float = 6.0
    seed: int = 42


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    validation_fraction: float = 0.10
    batch_size: int = 128
    max_epochs: int = 30
    early_stopping_patience: int = 5
    reduce_lr_patience: int = 3
    label_smoothing: float = 0.05


@dataclass(frozen=True)
class ApiConfig:
    max_batch_size: int = 32
    cors_allow_origins: tuple[str, ...] = ("http://localhost:8501",)
    request_id_header: str = "X-Request-Id"


@dataclass(frozen=True)
class AppConfig:
    num_classes: int = NUM_CLASSES
    log_level: str = os.environ.get("DV_LOG_LEVEL", "INFO")
    random_seed: int = _env_int("DV_SEED", 42)

    upload: UploadConfig = field(default_factory=UploadConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    canvas: CanvasConfig = field(default_factory=CanvasConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    api: ApiConfig = field(default_factory=ApiConfig)


CONFIG = AppConfig()

__all__ = [
    "AppConfig",
    "UploadConfig",
    "PreprocessingConfig",
    "ConfidenceConfig",
    "CanvasConfig",
    "AugmentationConfig",
    "TrainingConfig",
    "ApiConfig",
    "CONFIG",
    "paths",
]
