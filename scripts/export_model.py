#!/usr/bin/env python3
"""Promote a trained checkpoint to the deployed model artifact set.

Copies the chosen run's ``best.keras`` to ``models/digitvision.keras``,
optionally exports a TFLite version, and writes every metadata file the app
validates at startup (see ``src/models/registry.py``): metadata.json,
metrics.json, class_names.json, training_history.json, model_card.json.

This is the only place ``models/digitvision.keras`` is written — the
Streamlit app, API, and CLI only ever *read* it.

Usage:
    python scripts/export_model.py --run-name small_cnn --version 1.0.0
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tensorflow as tf
from tensorflow import keras

from src.constants import CLASS_NAMES, IMAGE_SIZE, PREPROCESSING_VERSION
from src.utils.helpers import file_checksum, write_json
from src.utils.paths import (
    CALIBRATION_FILE,
    CLASS_NAMES_FILE,
    COMPARISON_FILE,
    METADATA_FILE,
    METRICS_FILE,
    MODEL_CARD_FILE,
    MODEL_FILE,
    MODELS_DIR,
    TFLITE_FILE,
    TRAINING_HISTORY_FILE,
    ensure_dirs,
)

CHECKPOINT_ROOT = MODELS_DIR / "_checkpoints"


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a trained run as the deployed model artifact.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--selection-reason", default="")
    parser.add_argument("--no-tflite", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    best_path = CHECKPOINT_ROOT / args.run_name / "best.keras"
    state_path = CHECKPOINT_ROOT / args.run_name / "state.json"
    if not best_path.exists():
        print(f"No checkpoint found for {args.run_name}. Run scripts/train.py first.")
        return 1
    if not COMPARISON_FILE.exists():
        print("No comparison.json found. Run scripts/evaluate.py first.")
        return 1
    if not CALIBRATION_FILE.exists():
        print("No calibration.json found. Run scripts/calibrate.py first.")
        return 1

    comparison = json.loads(COMPARISON_FILE.read_text())
    if args.run_name not in comparison:
        print(
            f"{args.run_name} has not been evaluated yet. Run scripts/evaluate.py --run-names {args.run_name}."
        )
        return 1
    test_metrics = comparison[args.run_name]
    calibration = json.loads(CALIBRATION_FILE.read_text())
    train_state = json.loads(state_path.read_text()) if state_path.exists() else {}

    print(f"Loading {args.run_name} from {best_path}...")
    model = keras.models.load_model(best_path, compile=False)

    print(f"Saving deployed model to {MODEL_FILE}...")
    model.save(MODEL_FILE)
    model_checksum = file_checksum(MODEL_FILE)

    tflite_size = None
    if not args.no_tflite:
        try:
            print("Exporting TFLite model...")
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            tflite_model = converter.convert()
            TFLITE_FILE.write_bytes(tflite_model)
            tflite_size = TFLITE_FILE.stat().st_size
            print(f"Wrote {TFLITE_FILE} ({tflite_size / 1024:.1f} KB)")
        except Exception as exc:  # noqa: BLE001
            print(f"TFLite export skipped (non-fatal): {exc}")

    write_json(CLASS_NAMES_FILE, {"class_names": CLASS_NAMES})

    metadata = {
        "model_version": args.version,
        "architecture": args.run_name,
        "input_shape": [IMAGE_SIZE, IMAGE_SIZE, 1],
        "output_classes": CLASS_NAMES,
        "preprocessing_version": PREPROCESSING_VERSION,
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dataset_fingerprint": train_state.get("dataset_fingerprint", "mnist-keras-builtin"),
        "training_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "random_seed": 42,
        "parameter_count": test_metrics.get("param_count"),
        "model_checksum_sha256": model_checksum,
        "model_size_bytes": MODEL_FILE.stat().st_size,
        "tflite_size_bytes": tflite_size,
        "calibration_method": calibration.get("method"),
        "calibration_temperature": calibration.get("temperature"),
        "test_accuracy": test_metrics.get("accuracy"),
        "test_macro_f1": test_metrics.get("macro_f1"),
        "selection_reason": args.selection_reason,
        "epochs_completed": train_state.get("epochs_completed"),
        "best_val_accuracy": train_state.get("best_val_accuracy"),
        "train_seconds_total": train_state.get("train_seconds_total"),
        "benchmark_environment": f"{platform.machine()} / {platform.system()} / CPU-only, no GPU acceleration",
    }
    write_json(METADATA_FILE, metadata)
    write_json(METRICS_FILE, test_metrics)
    write_json(
        TRAINING_HISTORY_FILE,
        {
            "run_name": args.run_name,
            "accuracy": train_state.get("accuracy_history", []),
            "loss": train_state.get("loss_history", []),
            "val_accuracy": train_state.get("val_accuracy_history", []),
            "val_loss": train_state.get("val_loss_history", []),
            "lr": train_state.get("lr_history", []),
        },
    )

    model_card = {
        "name": "DigitVision Lab",
        "model_version": args.version,
        "architecture": args.run_name,
        "parameter_count": test_metrics.get("param_count"),
        "test_accuracy": test_metrics.get("accuracy"),
        "macro_f1": test_metrics.get("macro_f1"),
        "calibration_error_after": calibration.get("ece_after"),
        "calibration_temperature": calibration.get("temperature"),
        "single_inference_ms": test_metrics.get("single_inference_ms"),
        "model_size_bytes": MODEL_FILE.stat().st_size,
        "training_date": metadata["training_date"],
        "selection_reason": args.selection_reason,
        "intended_use": (
            "Education and demonstration of CNN-based digit recognition, uncertainty "
            "analysis, explainability, and robustness testing on MNIST-style input."
        ),
        "inappropriate_use": (
            "Bank cheques, legal records, exam sheets, medical records, identity "
            "documents, financial transactions, or any security-sensitive handwriting."
        ),
    }
    write_json(MODEL_CARD_FILE, model_card)

    print("\nExport complete:")
    print(f"  models/digitvision.keras  ({metadata['model_size_bytes'] / 1024:.1f} KB)")
    print(f"  test_accuracy = {metadata['test_accuracy']:.4f}")
    print(f"  calibration temperature = {metadata['calibration_temperature']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
