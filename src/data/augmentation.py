"""Label-preserving data augmentation for training only.

Applied exclusively to the training split (never validation/test — see
docs/PROJECT_AUDIT.md and docs/MODEL_CARD.md for why that separation
matters). Deliberately excludes horizontal/vertical flips, which are not
label-preserving for digits (a flipped 2 is not a 2).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from src.config import CONFIG

_AUG = CONFIG.augmentation


def build_augmentation_layer(seed: int | None = None) -> tf.keras.Sequential:
    """A small Keras preprocessing pipeline applied only during `model.fit`.

    Uses only rotation, translation, and zoom (all label-preserving for
    digits) plus mild contrast jitter. Elastic deformation and shear are
    intentionally left out of the default pipeline to avoid producing
    unrealistic digits; the ranges below are already configurable via
    ``src/config.py`` for experimentation.

    Each layer is given an explicit ``seed`` so repeated calls with the same
    seed are fully reproducible — relying solely on ``tf.random.set_seed``
    is not sufficient because each Keras random layer keeps its own internal
    stateful generator across invocations.
    """
    seed = seed if seed is not None else _AUG.seed
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(
                factor=_AUG.rotation_range_deg / 360.0, fill_mode="constant", fill_value=0.0, seed=seed
            ),
            tf.keras.layers.RandomTranslation(
                height_factor=_AUG.translate_fraction,
                width_factor=_AUG.translate_fraction,
                fill_mode="constant",
                fill_value=0.0,
                seed=seed,
            ),
            tf.keras.layers.RandomZoom(
                height_factor=(1 - _AUG.zoom_range[1], 1 - _AUG.zoom_range[0]),
                fill_mode="constant",
                fill_value=0.0,
                seed=seed,
            ),
            tf.keras.layers.RandomContrast(factor=(_AUG.contrast_range[1] - 1.0), seed=seed),
        ],
        name="digit_augmentation",
    )


def augment_batch_numpy(images: np.ndarray, seed: int | None = None) -> np.ndarray:
    """Apply the augmentation pipeline to a numpy batch (used for previews)."""
    seed = seed if seed is not None else _AUG.seed
    tf.random.set_seed(seed)
    layer = build_augmentation_layer(seed=seed)
    augmented = layer(images, training=True)
    return np.clip(np.asarray(augmented), 0.0, 1.0)
