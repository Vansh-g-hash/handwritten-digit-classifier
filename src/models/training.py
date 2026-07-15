"""Reproducible training loop shared by all three compared architectures.

Fixes every reproducibility gap identified in the audit: explicit seeding,
a real held-out validation set (never the test set), early stopping with
best-weight restoration, LR scheduling, and a CSV training log.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.data.augmentation import build_augmentation_layer
from src.data.loader import MnistSplits


@dataclass
class TrainResult:
    model: keras.Model
    history: dict[str, list[float]]
    train_seconds: float
    epochs_run: int
    best_val_accuracy: float


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_model(
    model: keras.Model,
    splits: MnistSplits,
    *,
    seed: int = 42,
    batch_size: int = 128,
    max_epochs: int = 30,
    early_stopping_patience: int = 5,
    reduce_lr_patience: int = 3,
    use_augmentation: bool = True,
    checkpoint_path: Path | None = None,
    csv_log_path: Path | None = None,
    verbose: int = 2,
) -> TrainResult:
    """Train ``model`` on ``splits`` with early stopping and best-weight restore."""
    set_global_seed(seed)

    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=early_stopping_patience,
            restore_best_weights=True,
            mode="max",
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=1e-6,
        ),
    ]
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_accuracy",
                save_best_only=True,
                mode="max",
            )
        )
    if csv_log_path is not None:
        csv_log_path.parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(keras.callbacks.CSVLogger(str(csv_log_path)))

    x_train, y_train = splits.x_train, splits.y_train
    if use_augmentation:
        aug = build_augmentation_layer()
        train_ds = (
            tf.data.Dataset.from_tensor_slices((x_train, y_train))
            .shuffle(4096, seed=seed)
            .batch(batch_size)
            .map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE)
        )
    else:
        train_ds = (
            tf.data.Dataset.from_tensor_slices((x_train, y_train))
            .shuffle(4096, seed=seed)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((splits.x_val, splits.y_val))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    start = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=max_epochs,
        callbacks=callbacks,
        verbose=verbose,
    )
    train_seconds = time.perf_counter() - start

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best_val_acc = max(hist.get("val_accuracy", [0.0]))

    return TrainResult(
        model=model,
        history=hist,
        train_seconds=train_seconds,
        epochs_run=len(hist.get("loss", [])),
        best_val_accuracy=best_val_acc,
    )
