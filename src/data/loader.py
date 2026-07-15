"""MNIST loading with a correct, stratified train/validation/test split.

The original project's fatal flaw was passing the test set as
``validation_data`` during training (see docs/PROJECT_AUDIT.md, section 3).
This module fixes that permanently: :func:`load_mnist_splits` carves a
stratified validation set out of the *training* images only, and the test
set is returned separately, untouched, for final evaluation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras

from src.utils.paths import DATA_GENERATED_DIR


@dataclass
class MnistSplits:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    fingerprint: str


def _normalize(images: np.ndarray) -> np.ndarray:
    return (images.astype("float32") / 255.0).reshape(-1, 28, 28, 1)


def _fingerprint(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        h.update(np.ascontiguousarray(arr).tobytes()[:2_000_000])
        h.update(str(arr.shape).encode())
    return h.hexdigest()[:16]


def load_mnist_splits(validation_fraction: float = 0.10, seed: int = 42) -> MnistSplits:
    """Load MNIST and produce a stratified train/val/test split.

    The Keras/TensorFlow MNIST loader caches the raw ``.npz`` under
    ``~/.keras/datasets`` after the first download, so repeated calls
    (e.g. in CI or across training runs) do not re-download the dataset.
    """
    (x_train_full, y_train_full), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=validation_fraction,
        random_state=seed,
        stratify=y_train_full,
    )

    fingerprint = _fingerprint(x_train_full, y_train_full, x_test, y_test)

    return MnistSplits(
        x_train=_normalize(x_train),
        y_train=y_train.astype("int64"),
        x_val=_normalize(x_val),
        y_val=y_val.astype("int64"),
        x_test=_normalize(x_test),
        y_test=y_test.astype("int64"),
        fingerprint=fingerprint,
    )


def save_sample_grid_arrays(splits: MnistSplits, n_per_class: int = 8) -> dict[str, np.ndarray]:
    """Build a small per-class sample dict from the training split, for the
    Dataset Explorer page. Cached to disk as a compact .npz so the page
    does not need to re-load all of MNIST at Streamlit runtime.
    """
    DATA_GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_GENERATED_DIR / "sample_grid.npz"
    samples: dict[str, np.ndarray] = {}
    for digit in range(10):
        idx = np.where(splits.y_train == digit)[0][:n_per_class]
        samples[str(digit)] = splits.x_train[idx, :, :, 0]
    np.savez_compressed(out_path, **samples)
    return samples
