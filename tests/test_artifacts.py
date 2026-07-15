"""Model artifact management tests: missing/corrupted artifacts, checksums, metadata."""

from __future__ import annotations

import json

import pytest

from src.models.registry import ArtifactError, load_active_model, validate_metadata
from src.utils.helpers import file_checksum


def test_missing_model_artifact_raises_friendly_error(tmp_path, monkeypatch):
    import src.models.registry as registry

    monkeypatch.setattr(registry, "MODEL_FILE", tmp_path / "does_not_exist.keras")
    with pytest.raises(ArtifactError, match="not found"):
        load_active_model()


def test_corrupted_model_artifact_raises_friendly_error(tmp_path, monkeypatch):
    import src.models.registry as registry

    bad_model = tmp_path / "corrupted.keras"
    bad_model.write_bytes(b"this is not a real keras file")
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"input_shape": [28, 28, 1]}))
    class_names = tmp_path / "class_names.json"
    class_names.write_text(json.dumps({"class_names": [str(i) for i in range(10)]}))

    monkeypatch.setattr(registry, "MODEL_FILE", bad_model)
    monkeypatch.setattr(registry, "METADATA_FILE", metadata)
    monkeypatch.setattr(registry, "CLASS_NAMES_FILE", class_names)
    monkeypatch.setattr(registry, "METRICS_FILE", tmp_path / "missing_metrics.json")
    monkeypatch.setattr(registry, "CALIBRATION_FILE", tmp_path / "missing_calibration.json")

    with pytest.raises(ArtifactError, match="could not be loaded"):
        load_active_model()


def test_incompatible_metadata_produces_warnings_not_crash():
    warnings = validate_metadata(
        {"tensorflow_version": "0.1.0", "python_version": "2.7.0", "input_shape": [1, 1, 1]}
    )
    assert len(warnings) >= 2


def test_compatible_metadata_produces_no_warnings():
    import platform

    import tensorflow as tf

    warnings = validate_metadata(
        {
            "tensorflow_version": tf.__version__,
            "python_version": platform.python_version(),
            "input_shape": [28, 28, 1],
        }
    )
    assert warnings == []


def test_checksum_validation_detects_tampering(tmp_path, monkeypatch):
    from tensorflow import keras

    import src.models.registry as registry

    model_path = tmp_path / "model.keras"
    inputs = keras.Input(shape=(28, 28, 1))
    outputs = keras.layers.Dense(10, activation="softmax")(keras.layers.Flatten()(inputs))
    keras.Model(inputs, outputs).save(model_path)

    real_checksum = file_checksum(model_path)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps({"model_checksum_sha256": "0" * 64, "input_shape": [28, 28, 1]}))
    class_names = tmp_path / "class_names.json"
    class_names.write_text(json.dumps({"class_names": [str(i) for i in range(10)]}))

    monkeypatch.setattr(registry, "MODEL_FILE", model_path)
    monkeypatch.setattr(registry, "METADATA_FILE", metadata_path)
    monkeypatch.setattr(registry, "CLASS_NAMES_FILE", class_names)
    monkeypatch.setattr(registry, "METRICS_FILE", tmp_path / "missing_metrics.json")
    monkeypatch.setattr(registry, "CALIBRATION_FILE", tmp_path / "missing_calibration.json")

    assert real_checksum != "0" * 64
    with pytest.raises(ArtifactError, match="checksum"):
        load_active_model()
