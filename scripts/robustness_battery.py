#!/usr/bin/env python3
"""Population-level robustness battery for trained checkpoints.

For each requested run, this applies every deterministic transform in
``src/models/robustness.py`` at severities [0.3, 0.6, 0.9] to a fixed,
seeded 800-image sample of the held-out MNIST test set, and measures
accuracy against the true labels after each transform. Results are merged
into ``models/robustness.json`` (read-merge-write, like scripts/evaluate.py)
so the Robustness Lab and Model Comparison pages never have to recompute
or fabricate a number.

This is a synthetic, narrow-slice robustness check -- see
docs/LIMITATIONS.md. It is not an adversarial-robustness or security
benchmark.

Usage:
    python scripts/robustness_battery.py --run-names small_cnn improved_cnn
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from tensorflow import keras

from src.data.loader import load_mnist_splits
from src.models.robustness import TRANSFORMS
from src.utils.logging import get_logger
from src.utils.paths import MODELS_DIR, ROBUSTNESS_FILE, ensure_dirs

logger = get_logger(__name__)
CHECKPOINT_ROOT = MODELS_DIR / "_checkpoints"
SEVERITIES = (0.3, 0.6, 0.9)
SAMPLE_SIZE = 800
SAMPLE_SEED = 42
TRANSFORM_SEED = 42

_META = {
    "note": (
        "Synthetic robustness battery on a fixed 800-image test-set sample, "
        "seed=42 transform seed. Simulates only a limited slice of "
        "real-world variation (see docs/LIMITATIONS.md)."
    ),
    "transforms_tested": list(TRANSFORMS.keys()),
    "severities_tested": list(SEVERITIES),
    "sample_size": SAMPLE_SIZE,
}


def discover_runs() -> list[str]:
    if not CHECKPOINT_ROOT.exists():
        return []
    return sorted(p.name for p in CHECKPOINT_ROOT.iterdir() if p.is_dir() and (p / "best.keras").exists())


def run_battery(model: keras.Model, x_sample: np.ndarray, y_sample: np.ndarray) -> dict:
    per_transform: dict[str, dict[str, float]] = {}
    all_accuracies: list[float] = []

    for name, transform_fn in TRANSFORMS.items():
        per_transform[name] = {}
        for severity in SEVERITIES:
            transformed = np.stack([transform_fn(img, severity, TRANSFORM_SEED) for img in x_sample], axis=0)
            probs = model.predict(transformed, verbose=0)
            preds = np.argmax(probs, axis=1)
            accuracy = float(np.mean(preds == y_sample))
            per_transform[name][str(severity)] = accuracy
            all_accuracies.append(accuracy)

    return {
        "mean_accuracy_across_all_transforms": float(np.mean(all_accuracies)),
        "per_transform": per_transform,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the robustness battery on trained checkpoints.")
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

    rng = np.random.default_rng(SAMPLE_SEED)
    sample_idx = rng.choice(len(splits.x_test), size=min(SAMPLE_SIZE, len(splits.x_test)), replace=False)
    x_sample = splits.x_test[sample_idx]
    y_sample = splits.y_test[sample_idx]
    print(f"Fixed test-set sample: {len(x_sample)} images (seed={SAMPLE_SEED}).")

    results: dict[str, dict] = {"_meta": _META}
    if ROBUSTNESS_FILE.exists():
        try:
            existing = json.loads(ROBUSTNESS_FILE.read_text())
            existing.pop("_meta", None)
            results.update(existing)
        except json.JSONDecodeError:
            pass

    for run_name in run_names:
        best_path = CHECKPOINT_ROOT / run_name / "best.keras"
        if not best_path.exists():
            print(f"Skipping {run_name}: no best.keras checkpoint found.")
            continue

        print(f"Running robustness battery for {run_name}...")
        model = keras.models.load_model(best_path, compile=False)
        t0 = time.perf_counter()
        result = run_battery(model, x_sample, y_sample)
        elapsed = time.perf_counter() - t0
        results[run_name] = result
        print(
            f"  mean_accuracy_across_all_transforms="
            f"{result['mean_accuracy_across_all_transforms']:.4f} ({elapsed:.1f}s)"
        )

    ROBUSTNESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(ROBUSTNESS_FILE, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
    print(f"Wrote robustness results for {len(results) - 1} model(s) to {ROBUSTNESS_FILE}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
