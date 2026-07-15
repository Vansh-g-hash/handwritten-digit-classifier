"""Full evaluation suite: accuracy family, confusion matrix, latency, size.

Produces the numbers used by the Home dashboard, Model Comparison, and
Error Analysis pages — all evaluation happens once (in scripts/evaluate.py)
and is cached to models/metrics.json; the app never recomputes metrics live.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from tensorflow import keras


@dataclass
class EvaluationResult:
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    top2_accuracy: float
    top3_accuracy: float
    cross_entropy: float
    per_class_precision: list[float]
    per_class_recall: list[float]
    per_class_f1: list[float]
    per_class_support: list[int]
    confusion: list[list[int]]
    confusion_normalized: list[list[float]]
    most_confused_pairs: list[dict]
    param_count: int
    model_size_bytes: int
    single_inference_ms: float
    batch_inference_ms_per_image: float

    def to_dict(self) -> dict:
        return asdict(self)


def _most_confused_pairs(cm: np.ndarray, top_n: int = 5) -> list[dict]:
    pairs = []
    n = cm.shape[0]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            pairs.append({"true": i, "predicted": j, "count": int(cm[i, j])})
    pairs.sort(key=lambda p: p["count"], reverse=True)
    return [p for p in pairs if p["count"] > 0][:top_n]


def benchmark_inference(
    model: keras.Model, x_sample: np.ndarray, batch_size: int = 64
) -> tuple[float, float]:
    """Return (single_image_ms, per_image_ms_in_batch), each averaged over a few runs."""
    _ = model.predict(x_sample[:1], verbose=0)  # warm up

    single_times = []
    for _ in range(20):
        t0 = time.perf_counter()
        model.predict(x_sample[:1], verbose=0)
        single_times.append((time.perf_counter() - t0) * 1000.0)

    batch = x_sample[:batch_size] if len(x_sample) >= batch_size else x_sample
    batch_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        model.predict(batch, verbose=0)
        batch_times.append((time.perf_counter() - t0) * 1000.0)

    single_ms = float(np.median(single_times))
    batch_ms_per_image = float(np.median(batch_times)) / max(1, len(batch))
    return single_ms, batch_ms_per_image


def evaluate_model(
    model: keras.Model,
    x_test: np.ndarray,
    y_test: np.ndarray,
    model_path: Path | None = None,
) -> EvaluationResult:
    probs = model.predict(x_test, verbose=0)
    preds = np.argmax(probs, axis=1)

    accuracy = float((preds == y_test).mean())
    macro_precision = float(precision_score(y_test, preds, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_test, preds, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))

    labels = list(range(probs.shape[1]))
    top2 = float(top_k_accuracy_score(y_test, probs, k=2, labels=labels))
    top3 = float(top_k_accuracy_score(y_test, probs, k=3, labels=labels))
    ce = float(log_loss(y_test, probs, labels=labels))

    per_class_precision = precision_score(y_test, preds, average=None, zero_division=0, labels=labels)
    per_class_recall = recall_score(y_test, preds, average=None, zero_division=0, labels=labels)
    per_class_f1 = f1_score(y_test, preds, average=None, zero_division=0, labels=labels)
    per_class_support = [int((y_test == c).sum()) for c in labels]

    cm = confusion_matrix(y_test, preds, labels=labels)
    cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)

    param_count = int(model.count_params())
    model_size_bytes = int(model_path.stat().st_size) if model_path and model_path.exists() else 0

    single_ms, batch_ms = benchmark_inference(model, x_test)

    return EvaluationResult(
        accuracy=accuracy,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        top2_accuracy=top2,
        top3_accuracy=top3,
        cross_entropy=ce,
        per_class_precision=[float(v) for v in per_class_precision],
        per_class_recall=[float(v) for v in per_class_recall],
        per_class_f1=[float(v) for v in per_class_f1],
        per_class_support=per_class_support,
        confusion=cm.tolist(),
        confusion_normalized=cm_norm.tolist(),
        most_confused_pairs=_most_confused_pairs(cm),
        param_count=param_count,
        model_size_bytes=model_size_bytes,
        single_inference_ms=single_ms,
        batch_inference_ms_per_image=batch_ms,
    )
