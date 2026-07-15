"""Robust model artifact loading and validation.

Replaces the original project's fragile ``tf.keras.models.load_model("digit_model.h5")``
(a bare relative path, no validation, no error handling) with a single
entry point that: resolves paths via ``src/utils/paths.py``, validates the
saved metadata against the running TensorFlow/Python versions, checks a
stored checksum, and fails with a clear, actionable message instead of a
raw traceback.

Trust model: this app only ever loads artifacts that were produced by
``scripts/train.py``/``scripts/export_model.py`` in this repository. It
never loads a user-uploaded model file of any kind (Keras, H5, SavedModel,
pickle, or joblib) — see docs/SECURITY.md.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass

import tensorflow as tf
from tensorflow import keras

from src.utils.helpers import file_checksum, read_json
from src.utils.logging import get_logger
from src.utils.paths import (
    CALIBRATION_FILE,
    CLASS_NAMES_FILE,
    METADATA_FILE,
    METRICS_FILE,
    MODEL_FILE,
)

logger = get_logger(__name__)


class ArtifactError(RuntimeError):
    """Raised when a model artifact is missing, corrupted, or incompatible."""


@dataclass
class LoadedModel:
    model: keras.Model
    metadata: dict
    metrics: dict
    calibration: dict
    class_names: list[str]


def _require_file(path, friendly_name: str):
    if not path.exists():
        raise ArtifactError(
            f"{friendly_name} not found at {path.name}. Run `python scripts/train.py` "
            f"and `python scripts/evaluate.py` to generate model artifacts before "
            f"starting the app."
        )


def validate_metadata(metadata: dict) -> list[str]:
    """Return a list of compatibility warnings (empty if everything matches)."""
    warnings: list[str] = []
    expected_tf = metadata.get("tensorflow_version")
    if expected_tf and expected_tf.split(".")[0] != tf.__version__.split(".")[0]:
        warnings.append(
            f"Model was trained with TensorFlow {expected_tf}, but this environment "
            f"has {tf.__version__}. Predictions should still work but have not been "
            f"re-validated against this TF version."
        )
    expected_py = metadata.get("python_version")
    running_py = platform.python_version()
    if expected_py and expected_py.split(".")[:2] != running_py.split(".")[:2]:
        warnings.append(
            f"Model was trained with Python {expected_py}; this environment runs " f"Python {running_py}."
        )
    if metadata.get("input_shape") != [28, 28, 1]:
        warnings.append("Unexpected input shape recorded in metadata.json.")
    return warnings


def load_active_model() -> LoadedModel:
    """Load the model, metadata, calibration, and class names — validated and cached-friendly.

    Intended to be wrapped by ``st.cache_resource`` at the call site so the
    (relatively expensive) model load only happens once per Streamlit
    session, not on every rerun.
    """
    _require_file(MODEL_FILE, "Trained model")
    _require_file(METADATA_FILE, "Model metadata")
    _require_file(CLASS_NAMES_FILE, "Class names file")

    metadata = read_json(METADATA_FILE)

    expected_checksum = metadata.get("model_checksum_sha256")
    if expected_checksum:
        actual_checksum = file_checksum(MODEL_FILE)
        if actual_checksum != expected_checksum:
            raise ArtifactError(
                "Model checksum does not match metadata.json. The artifact may be "
                "corrupted or was not produced by this repository's training "
                "pipeline. Re-run `python scripts/train.py`."
            )

    for warning in validate_metadata(metadata):
        logger.warning("Model metadata compatibility warning: %s", warning)

    try:
        model = keras.models.load_model(MODEL_FILE, compile=False)
    except Exception as exc:  # noqa: BLE001 - re-raised as a friendly ArtifactError
        raise ArtifactError(
            "The trained model file could not be loaded. It may be corrupted or "
            "incompatible with the installed TensorFlow version. Re-run "
            "`python scripts/train.py`."
        ) from exc

    metrics = read_json(METRICS_FILE) if METRICS_FILE.exists() else {}
    calibration = read_json(CALIBRATION_FILE) if CALIBRATION_FILE.exists() else {"temperature": 1.0}
    class_names = read_json(CLASS_NAMES_FILE).get("class_names", [str(i) for i in range(10)])

    logger.info(
        "Loaded model version=%s architecture=%s params=%s",
        metadata.get("model_version", "unknown"),
        metadata.get("architecture", "unknown"),
        metadata.get("parameter_count", "unknown"),
    )

    return LoadedModel(
        model=model, metadata=metadata, metrics=metrics, calibration=calibration, class_names=class_names
    )
