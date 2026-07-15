#!/usr/bin/env python3
"""Fit temperature scaling for the selected model on the validation split.

Calibration is fit ONLY on validation data (never the test set — see
docs/PROJECT_AUDIT.md and docs/MODEL_CARD.md). Writes ``models/calibration.json``
with the fitted temperature plus before/after ECE, Brier score, NLL, and
reliability-diagram bins so the app can show both raw and calibrated
probabilities honestly.

Usage:
    python scripts/calibrate.py --run-name small_cnn
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensorflow import keras

from src.data.loader import load_mnist_splits
from src.models.calibration import calibrate_model
from src.utils.helpers import write_json
from src.utils.paths import CALIBRATION_FILE, MODELS_DIR, ensure_dirs

CHECKPOINT_ROOT = MODELS_DIR / "_checkpoints"


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit temperature scaling on the validation split.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    best_path = CHECKPOINT_ROOT / args.run_name / "best.keras"
    if not best_path.exists():
        print(f"No checkpoint found for {args.run_name} at {best_path}. Run scripts/train.py first.")
        return 1

    print(f"Loading MNIST splits (seed={args.seed})...")
    splits = load_mnist_splits(seed=args.seed)

    print(f"Loading {args.run_name}...")
    model = keras.models.load_model(best_path, compile=False)

    print("Computing validation-set softmax probabilities...")
    val_probs = model.predict(splits.x_val, verbose=0)

    print("Fitting temperature scaling on the validation split...")
    result = calibrate_model(val_probs, splits.y_val)

    print(
        f"Temperature = {result.temperature:.4f}\n"
        f"ECE:   {result.ece_before:.4f} -> {result.ece_after:.4f}\n"
        f"Brier: {result.brier_before:.4f} -> {result.brier_after:.4f}\n"
        f"NLL:   {result.nll_before:.4f} -> {result.nll_after:.4f}"
    )

    payload = result.to_dict()
    payload["run_name"] = args.run_name
    payload["method"] = "temperature_scaling"
    payload["fit_on"] = "validation_split"
    payload["note"] = (
        "Fitted once on the validation split (never the test set). Temperature > 1 "
        "means the model's raw softmax was overconfident and calibration makes "
        "probabilities more conservative; temperature < 1 means the opposite."
    )
    write_json(CALIBRATION_FILE, payload)
    print(f"Wrote {CALIBRATION_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
