#!/usr/bin/env python3
"""Reproducible training entry point.

Usage:
    python scripts/train.py --architecture improved_cnn
    python scripts/train.py --architecture improved_cnn --epochs-per-call 3
    python scripts/train.py --architecture improved_cnn --no-augmentation

This script is resumable by design: it saves a checkpoint and a small JSON
training-state file after every call, and picks up where it left off on the
next invocation (matching ``epochs_completed`` against ``--max-epochs`` and
applying early stopping across calls, not just within a single call). This
matters in constrained/CI-like environments where a single process cannot
run uninterrupted for the full training duration.

The model is never trained automatically when the Streamlit app starts —
this script must be run explicitly, exactly as the project spec requires.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tensorflow as tf
from tensorflow import keras

from src.config import CONFIG
from src.data.augmentation import build_augmentation_layer
from src.data.loader import load_mnist_splits
from src.models.architectures import ARCHITECTURES, _loss_for
from src.models.training import set_global_seed
from src.utils.logging import get_logger
from src.utils.paths import MODELS_DIR, ensure_dirs

logger = get_logger(__name__)

CHECKPOINT_ROOT = MODELS_DIR / "_checkpoints"


def _state_path(run_name: str) -> Path:
    return CHECKPOINT_ROOT / run_name / "state.json"


def _model_path(run_name: str) -> Path:
    return CHECKPOINT_ROOT / run_name / "latest.keras"


def _best_model_path(run_name: str) -> Path:
    return CHECKPOINT_ROOT / run_name / "best.keras"


def load_state(architecture: str) -> dict:
    path = _state_path(architecture)
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {
        "epochs_completed": 0,
        "best_val_accuracy": -1.0,
        "best_epoch": -1,
        "val_accuracy_history": [],
        "val_loss_history": [],
        "accuracy_history": [],
        "loss_history": [],
        "lr_history": [],
        "done": False,
        "train_seconds_total": 0.0,
        "current_lr": 1e-3,
        "best_val_loss": float("inf"),
        "val_loss_wait": 0,
    }


def save_state(architecture: str, state: dict) -> None:
    path = _state_path(architecture)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)


def build_dataset(x, y, batch_size, seed, augment):
    ds = tf.data.Dataset.from_tensor_slices((x, y)).shuffle(4096, seed=seed).batch(batch_size)
    if augment:
        aug = build_augmentation_layer()
        ds = ds.map(lambda a, b: (aug(a, training=True), b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a DigitVision Lab candidate architecture.")
    parser.add_argument("--architecture", required=True, choices=list(ARCHITECTURES.keys()))
    parser.add_argument("--epochs-per-call", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=CONFIG.training.max_epochs)
    parser.add_argument("--patience", type=int, default=CONFIG.training.early_stopping_patience)
    parser.add_argument("--batch-size", type=int, default=CONFIG.training.batch_size)
    parser.add_argument("--seed", type=int, default=CONFIG.training.seed)
    parser.add_argument("--label-smoothing", type=float, default=CONFIG.training.label_smoothing)
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--reset", action="store_true", help="Discard any existing checkpoint/state.")
    parser.add_argument(
        "--run-name",
        default=None,
        help="Checkpoint folder name (defaults to --architecture). Use this to train the same "
        "architecture under two different protocols, e.g. 'improved_cnn_no_aug', without "
        "overwriting the augmented run.",
    )
    args = parser.parse_args()
    run_name = args.run_name or args.architecture

    ensure_dirs()
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    (CHECKPOINT_ROOT / run_name).mkdir(parents=True, exist_ok=True)

    if args.reset:
        for p in (_state_path(run_name), _model_path(run_name), _best_model_path(run_name)):
            p.unlink(missing_ok=True)

    set_global_seed(args.seed)
    state = load_state(run_name)

    if state["done"]:
        print(
            f"[{run_name}] already finished at epoch {state['epochs_completed']} "
            f"(best val_accuracy={state['best_val_accuracy']:.4f}). Use --reset to retrain."
        )
        return 0

    print(f"Loading MNIST splits (seed={args.seed})...")
    splits = load_mnist_splits(validation_fraction=CONFIG.training.validation_fraction, seed=args.seed)

    model_path = _model_path(run_name)
    if model_path.exists():
        print(f"Resuming {run_name} from checkpoint at epoch {state['epochs_completed']}.")
        model = keras.models.load_model(model_path, compile=False)
        # Recompile with the same loss/metric configuration used at build time
        # (the optimizer's own moment estimates restart, which is an
        # acceptable, documented tradeoff for cross-process resumability).
        model.compile(
            optimizer=keras.optimizers.Adam(state.get("current_lr", 1e-3)),
            loss=_loss_for(args.label_smoothing),
            metrics=["accuracy"],
        )
    else:
        print(f"Building fresh {args.architecture} model.")
        model = ARCHITECTURES[args.architecture](label_smoothing=args.label_smoothing)

    train_ds = build_dataset(
        splits.x_train, splits.y_train, args.batch_size, args.seed, augment=not args.no_augmentation
    )
    val_ds = build_dataset(splits.x_val, splits.y_val, args.batch_size, args.seed, augment=False)

    target_epoch = min(args.max_epochs, state["epochs_completed"] + args.epochs_per_call)
    if target_epoch <= state["epochs_completed"]:
        print("Nothing to do: max epochs already reached.")
        state["done"] = True
        save_state(run_name, state)
        return 0

    print(f"Training epochs {state['epochs_completed']} -> {target_epoch} (max {args.max_epochs})...")

    # NOTE: keras.callbacks.ReduceLROnPlateau is intentionally NOT used here.
    # Its "wait" counter lives only in memory and would silently reset to 0
    # every time this script is re-invoked as a fresh process (which happens
    # on every resumed chunk) - it would never actually fire. Instead, LR
    # decay is tracked explicitly in state.json (see below) so it survives
    # across process restarts, exactly like early stopping does.
    csv_log_path = CHECKPOINT_ROOT / run_name / "training_log.csv"
    callbacks = [
        keras.callbacks.CSVLogger(str(csv_log_path), append=csv_log_path.exists()),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=state["epochs_completed"],
        epochs=target_epoch,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed = time.perf_counter() - t0
    state["train_seconds_total"] += elapsed

    hist = history.history
    for key, dest in (
        ("val_accuracy", "val_accuracy_history"),
        ("val_loss", "val_loss_history"),
        ("accuracy", "accuracy_history"),
        ("loss", "loss_history"),
    ):
        state[dest].extend(float(v) for v in hist.get(key, []))
    state["lr_history"].extend([state.get("current_lr", 1e-3)] * len(hist.get("loss", [])))

    state["epochs_completed"] = target_epoch
    model.save(model_path)

    # Manual, cross-call ReduceLROnPlateau equivalent (see note above).
    for val_loss in hist.get("val_loss", []):
        if val_loss < state["best_val_loss"] - 1e-4:
            state["best_val_loss"] = val_loss
            state["val_loss_wait"] = 0
        else:
            state["val_loss_wait"] += 1
    if state["val_loss_wait"] >= CONFIG.training.reduce_lr_patience:
        new_lr = max(1e-6, state.get("current_lr", 1e-3) * 0.5)
        print(f"Reducing learning rate: {state.get('current_lr', 1e-3):.2e} -> {new_lr:.2e}")
        state["current_lr"] = new_lr
        state["val_loss_wait"] = 0

    improved = False
    for i, val_acc in enumerate(state["val_accuracy_history"]):
        if val_acc > state["best_val_accuracy"]:
            state["best_val_accuracy"] = val_acc
            state["best_epoch"] = i
            improved = True
    if improved:
        model.save(_best_model_path(run_name))
        print(f"New best val_accuracy: {state['best_val_accuracy']:.4f} at epoch {state['best_epoch']}.")

    epochs_since_best = (len(state["val_accuracy_history"]) - 1) - state["best_epoch"]
    if epochs_since_best >= args.patience:
        state["done"] = True
        print(f"Early stopping: no improvement in {epochs_since_best} epochs (patience={args.patience}).")
    elif state["epochs_completed"] >= args.max_epochs:
        state["done"] = True
        print("Reached max epochs.")

    save_state(run_name, state)
    print(
        f"[{run_name}] epochs_completed={state['epochs_completed']} "
        f"best_val_accuracy={state['best_val_accuracy']:.4f} done={state['done']} "
        f"elapsed_this_call={elapsed:.1f}s total={state['train_seconds_total']:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
