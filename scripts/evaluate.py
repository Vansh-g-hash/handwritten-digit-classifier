#!/usr/bin/env python3
"""Evaluate every trained checkpoint on the held-out MNIST test set.

The test set (10,000 images) is never touched during training or
calibration — this script is the only place it is used, exactly once per
model, matching the split introduced in ``src/data/loader.py``. Results for
every checkpoint under ``models/_checkpoints/`` are written to
``models/comparison.json`` so the Model Comparison page never has to
recompute or fabricate a number.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --run-names small_cnn improved_cnn
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensorflow import keras

from src.data.loader import load_mnist_splits
from src.models.evaluation import evaluate_model
from src.utils.logging import get_logger
from src.utils.paths import COMPARISON_FILE, MODELS_DIR, ensure_dirs

logger = get_logger(__name__)
CHECKPOINT_ROOT = MODELS_DIR / "_checkpoints"

ARCHITECTURE_DESCRIPTIONS = {
    "baseline_dense": "Dense(128)-Dropout-Dense(64)-Dense(10); no convolutions.",
    "small_cnn": "Conv(32)-Pool-Conv(64)-Pool-Dense(128)-Dense(10); the original project's architecture.",
    "improved_cnn_no_aug": "Conv(16,32,64) with BatchNorm+Dropout+L2, trained WITHOUT augmentation.",
    "improved_cnn": "Conv(16,32,64) with BatchNorm+Dropout+L2, trained WITH label-preserving augmentation.",
}


def discover_runs() -> list[str]:
    if not CHECKPOINT_ROOT.exists():
        return []
    return sorted(p.name for p in CHECKPOINT_ROOT.iterdir() if p.is_dir() and (p / "best.keras").exists())


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoints on the MNIST test set.")
    parser.add_argument("--run-names", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    run_names = args.run_names or discover_runs()
    if not run_names:
        print("No trained checkpoints found under models/_checkpoints/. Run scripts/train.py first.")
        return 1

    print(f"Loading MNIST splits (seed={args.seed})...")
    splits = load_mnist_splits(seed=args.seed)
    print(f"Test set size: {len(splits.x_test)} images (held out, used only here).")

    results: dict[str, dict] = {}
    if COMPARISON_FILE.exists():
        try:
            results = json.loads(COMPARISON_FILE.read_text())
        except json.JSONDecodeError:
            results = {}
    for run_name in run_names:
        best_path = CHECKPOINT_ROOT / run_name / "best.keras"
        if not best_path.exists():
            print(f"Skipping {run_name}: no best.keras checkpoint found.")
            continue

        print(f"Evaluating {run_name}...")
        model = keras.models.load_model(best_path, compile=False)

        state_path = CHECKPOINT_ROOT / run_name / "state.json"
        train_state = json.loads(state_path.read_text()) if state_path.exists() else {}

        t0 = time.perf_counter()
        result = evaluate_model(model, splits.x_test, splits.y_test, model_path=best_path)
        eval_seconds = time.perf_counter() - t0

        results[run_name] = {
            "architecture": run_name,
            "description": ARCHITECTURE_DESCRIPTIONS.get(run_name, ""),
            "used_augmentation": run_name == "improved_cnn",
            "train_seconds_total": train_state.get("train_seconds_total"),
            "epochs_completed": train_state.get("epochs_completed"),
            "best_val_accuracy": train_state.get("best_val_accuracy"),
            "eval_seconds": eval_seconds,
            **result.to_dict(),
        }
        print(
            f"  test_accuracy={result.accuracy:.4f} macro_f1={result.macro_f1:.4f} "
            f"params={result.param_count} single_ms={result.single_inference_ms:.2f}"
        )

    COMPARISON_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(COMPARISON_FILE, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True, default=str)
    print(f"Wrote comparison results for {len(results)} model(s) to {COMPARISON_FILE}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
