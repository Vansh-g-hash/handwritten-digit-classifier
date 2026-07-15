"""Shared pytest fixtures.

Tests avoid retraining the full model: a tiny, fast-to-build CNN fixture
(``tiny_model``) is used wherever a real ``keras.Model`` object is needed,
and the real trained artifacts under ``models/`` are used read-only where
appropriate (skipped if absent, e.g. in a clean CI checkout without
running the training pipeline first).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import IMAGE_SIZE


@pytest.fixture(scope="session")
def tiny_model():
    """A tiny, fast-to-train Keras model with the same I/O shape as the real one."""
    from tensorflow import keras

    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1))
    x = keras.layers.Conv2D(4, 3, activation="relu")(inputs)
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dense(10, activation="softmax")(x)
    model = keras.Model(inputs, x, name="tiny_test_model")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    rng = np.random.default_rng(0)
    x_train = rng.random((32, IMAGE_SIZE, IMAGE_SIZE, 1)).astype("float32")
    y_train = rng.integers(0, 10, size=32)
    model.fit(x_train, y_train, epochs=1, verbose=0)
    return model


@pytest.fixture
def blank_image_array() -> np.ndarray:
    return np.zeros((100, 100), dtype=np.uint8)


@pytest.fixture
def noise_image_array() -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, size=(100, 100), dtype=np.uint8)


@pytest.fixture
def synthetic_digit_array() -> np.ndarray:
    """A crude but legible synthetic digit-like blob (dark on light), for
    fast offline tests that shouldn't depend on downloading MNIST."""
    from src.data.synthetic import inverted_digit_image

    ones = np.ones((28, 28), dtype=np.float32)
    ones[8:20, 10:18] = 0.0  # simple rectangle stroke, roughly digit-shaped
    return inverted_digit_image(ones)


@pytest.fixture
def png_bytes_factory():
    def _make(arr: np.ndarray, fmt: str = "PNG") -> bytes:
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(arr.astype("uint8")).save(buf, format=fmt)
        return buf.getvalue()

    return _make


@pytest.fixture(scope="session")
def models_available() -> bool:
    from src.utils.paths import MODEL_FILE

    return MODEL_FILE.exists()
