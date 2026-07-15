"""Candidate architectures compared during training (see scripts/train.py).

Three deliberately simple, appropriately-sized models for 28x28 digits — no
pretrained vision backbone is used, since that would be unjustified
complexity for a 10-class, 28x28, single-channel problem (see
docs/MODEL_CARD.md, "Architecture Selection").
"""

from __future__ import annotations

from collections.abc import Callable

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.constants import IMAGE_SIZE, NUM_CLASSES


def sparse_crossentropy_with_smoothing(num_classes: int = NUM_CLASSES, label_smoothing: float = 0.0):
    """Sparse-label-friendly crossentropy that still supports label smoothing.

    Keras's built-in ``SparseCategoricalCrossentropy`` does not accept
    ``label_smoothing`` (only the one-hot ``CategoricalCrossentropy`` does).
    Rather than switching the whole pipeline to one-hot labels — which the
    project spec asks to avoid unless clearly justified — this wraps a
    one-hot conversion *inside* the loss function only, so labels stay
    sparse integers everywhere else (datasets, metrics, evaluation).
    """

    def loss_fn(y_true, y_pred):
        y_true_int = tf.cast(y_true, tf.int32)
        one_hot = tf.one_hot(y_true_int, num_classes)
        return keras.losses.categorical_crossentropy(one_hot, y_pred, label_smoothing=label_smoothing)

    return loss_fn


def _loss_for(label_smoothing: float):
    if label_smoothing and label_smoothing > 0:
        return sparse_crossentropy_with_smoothing(NUM_CLASSES, label_smoothing)
    return keras.losses.SparseCategoricalCrossentropy()


def build_baseline_dense(label_smoothing: float = 0.0) -> keras.Model:
    """A small dense-network baseline — no convolutions at all.

    Establishes the floor: how well can a non-convolutional model do on
    MNIST? Useful context for judging whether the CNNs' extra complexity is
    actually earning its keep.
    """
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1), name="digit_image")
    x = layers.Flatten()(inputs)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="baseline_dense")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=_loss_for(label_smoothing),
        metrics=["accuracy"],
    )
    return model


def build_small_cnn(label_smoothing: float = 0.0) -> keras.Model:
    """The original project's architecture, kept as the CNN baseline.

    Conv(32)->Pool->Conv(64)->Pool->Dense(128)->Dense(10). No regularization.
    """
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1), name="digit_image")
    x = layers.Conv2D(32, 3, activation="relu")(inputs)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="small_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=_loss_for(label_smoothing),
        metrics=["accuracy"],
    )
    return model


def build_improved_cnn(label_smoothing: float = 0.05, weight_decay: float = 1e-4) -> keras.Model:
    """The final selected architecture: batch norm, dropout, sensible filter
    progression (16->32->64), and L2 weight decay on the dense head.

    This is deliberately still a *small* CNN — going deeper or wider than
    this for 28x28 single-digit classification would be complexity without
    justification (see docs/MODEL_CARD.md).
    """
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1), name="digit_image")

    x = layers.Conv2D(16, 3, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, 3, padding="same", use_bias=False, name="last_conv")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(weight_decay))(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="improved_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=_loss_for(label_smoothing),
        metrics=["accuracy"],
    )
    return model


ARCHITECTURES: dict[str, Callable[..., keras.Model]] = {
    "baseline_dense": build_baseline_dense,
    "small_cnn": build_small_cnn,
    "improved_cnn": build_improved_cnn,
}
