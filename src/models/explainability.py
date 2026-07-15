"""Explainability methods: Grad-CAM, vanilla saliency, integrated gradients,
and occlusion sensitivity.

Every function here returns a plain ``np.ndarray`` heatmap the same size as
the model input (or a small map that the caller resizes), plus falls back
gracefully (raising :class:`ExplainabilityError` with a clear message)
rather than crashing the page if a method cannot run for the current model.

Important caveat, repeated throughout the UI: attribution maps show which
input regions influenced the output numerically. They do not prove causal
reasoning, and noisy saliency maps should not be over-interpreted — see
docs/EXPLAINABILITY.md.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras


class ExplainabilityError(RuntimeError):
    """Raised when an explanation method cannot be computed for this model."""


def _find_last_conv_layer(model: keras.Model) -> str:
    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Conv2D):
            return layer.name
    raise ExplainabilityError("This model has no convolutional layer; Grad-CAM is unavailable.")


def grad_cam(
    model: keras.Model, image: np.ndarray, class_index: int, layer_name: str | None = None
) -> np.ndarray:
    """Grad-CAM heatmap (Selvaraju et al., 2017), normalized to [0, 1].

    ``image`` is a single (28, 28, 1) float32 array in [0, 1].
    """
    try:
        target_layer = layer_name or _find_last_conv_layer(model)
        grad_model = keras.Model(
            inputs=model.inputs, outputs=[model.get_layer(target_layer).output, model.output]
        )
        batch = tf.convert_to_tensor(image[np.newaxis, ...])
        with tf.GradientTape() as tape:
            conv_output, predictions = grad_model(batch)
            loss = predictions[:, class_index]
        grads = tape.gradient(loss, conv_output)
        if grads is None:
            raise ExplainabilityError("Gradients could not be computed for Grad-CAM.")
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_output = conv_output[0]
        heatmap = tf.reduce_sum(conv_output * pooled_grads, axis=-1)
        heatmap = tf.nn.relu(heatmap)
        heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
        heatmap_np = heatmap.numpy()
        resized = np.array(tf.image.resize(heatmap_np[..., np.newaxis], image.shape[:2], method="bilinear"))[
            ..., 0
        ]
        return np.clip(resized, 0.0, 1.0)
    except ExplainabilityError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ExplainabilityError(f"Grad-CAM failed: {exc}") from exc


def vanilla_saliency(model: keras.Model, image: np.ndarray, class_index: int) -> np.ndarray:
    """|d(class score)/d(pixel)|, normalized to [0, 1]."""
    try:
        batch = tf.Variable(image[np.newaxis, ...], dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(batch)
            predictions = model(batch, training=False)
            loss = predictions[:, class_index]
        grads = tape.gradient(loss, batch)
        if grads is None:
            raise ExplainabilityError("Gradients could not be computed for saliency.")
        saliency = tf.reduce_max(tf.abs(grads), axis=-1)[0].numpy()
        max_val = saliency.max()
        return saliency / max_val if max_val > 1e-8 else saliency
    except ExplainabilityError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ExplainabilityError(f"Saliency computation failed: {exc}") from exc


def integrated_gradients(
    model: keras.Model, image: np.ndarray, class_index: int, steps: int = 30
) -> np.ndarray:
    """Integrated Gradients (Sundararajan et al., 2017) against a black baseline."""
    try:
        baseline = np.zeros_like(image, dtype=np.float32)
        alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
        interpolated = np.array([baseline + a * (image - baseline) for a in alphas], dtype=np.float32)
        batch = tf.Variable(interpolated, dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(batch)
            predictions = model(batch, training=False)
            target = predictions[:, class_index]
        grads = tape.gradient(target, batch)
        if grads is None:
            raise ExplainabilityError("Gradients could not be computed for integrated gradients.")
        avg_grads = (grads[:-1] + grads[1:]) / 2.0
        avg_grads = tf.reduce_mean(avg_grads, axis=0)
        attributions = (image - baseline) * avg_grads.numpy()
        attribution_map = np.abs(attributions).sum(axis=-1)
        max_val = attribution_map.max()
        return attribution_map / max_val if max_val > 1e-8 else attribution_map
    except ExplainabilityError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ExplainabilityError(f"Integrated gradients failed: {exc}") from exc


def occlusion_sensitivity(
    model: keras.Model, image: np.ndarray, class_index: int, patch_size: int = 4, stride: int = 2
) -> np.ndarray:
    """Slide an occluding patch across the image; measure the drop in class score."""
    try:
        h, w = image.shape[:2]
        base_score = float(model.predict(image[np.newaxis, ...], verbose=0)[0, class_index])
        heatmap = np.zeros((h, w), dtype=np.float32)
        counts = np.zeros((h, w), dtype=np.float32)

        batches = []
        positions = []
        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                occluded = image.copy()
                occluded[y : y + patch_size, x : x + patch_size, :] = 0.0
                batches.append(occluded)
                positions.append((y, x))

        preds = model.predict(np.stack(batches, axis=0), verbose=0)[:, class_index]
        for (y, x), score in zip(positions, preds, strict=False):
            drop = max(0.0, base_score - float(score))
            heatmap[y : y + patch_size, x : x + patch_size] += drop
            counts[y : y + patch_size, x : x + patch_size] += 1

        counts = np.clip(counts, 1, None)
        heatmap = heatmap / counts
        max_val = heatmap.max()
        return heatmap / max_val if max_val > 1e-8 else heatmap
    except Exception as exc:  # noqa: BLE001
        raise ExplainabilityError(f"Occlusion sensitivity failed: {exc}") from exc
