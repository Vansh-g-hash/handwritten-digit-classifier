"""Centralized, filesystem-independent path resolution.

Every path in the application is derived from ``PROJECT_ROOT`` so the app
behaves identically regardless of the current working directory it was
launched from (a real bug in the original project, which used bare
relative filenames like ``"digit_model.h5"``).
"""

from __future__ import annotations

from pathlib import Path

# src/utils/paths.py -> src/utils -> src -> <project root>
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

MODELS_DIR: Path = PROJECT_ROOT / "models"
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_SAMPLES_DIR: Path = DATA_DIR / "samples"
DATA_GENERATED_DIR: Path = DATA_DIR / "generated"
DATA_REPORTS_DIR: Path = DATA_DIR / "reports"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
LOGS_DIR: Path = PROJECT_ROOT / ".logs"

# Canonical artifact files (see docs/ARCHITECTURE.md for the full list).
MODEL_FILE: Path = MODELS_DIR / "digitvision.keras"
MODEL_BASELINE_FILE: Path = MODELS_DIR / "baseline_dense.keras"
MODEL_SMALL_CNN_FILE: Path = MODELS_DIR / "small_cnn.keras"
TFLITE_FILE: Path = MODELS_DIR / "digitvision.tflite"
METADATA_FILE: Path = MODELS_DIR / "metadata.json"
METRICS_FILE: Path = MODELS_DIR / "metrics.json"
CALIBRATION_FILE: Path = MODELS_DIR / "calibration.json"
CLASS_NAMES_FILE: Path = MODELS_DIR / "class_names.json"
MODEL_CARD_FILE: Path = MODELS_DIR / "model_card.json"
COMPARISON_FILE: Path = MODELS_DIR / "comparison.json"
TRAINING_HISTORY_FILE: Path = MODELS_DIR / "training_history.json"
ROBUSTNESS_FILE: Path = MODELS_DIR / "robustness.json"


def ensure_dirs() -> None:
    """Create all writable directories the app expects to exist."""
    for d in (
        MODELS_DIR,
        DATA_SAMPLES_DIR,
        DATA_GENERATED_DIR,
        DATA_REPORTS_DIR,
        LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
