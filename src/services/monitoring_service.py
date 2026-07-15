"""Offline, educational drift monitoring for a user-supplied image batch.

This is explicitly NOT live production monitoring — there is no real
traffic, no real users, and nothing is persisted between sessions. It
compares simple statistics of an uploaded batch against reference MNIST
statistics computed once at training time, purely as a teaching tool for
what dataset/prediction drift monitoring looks like in practice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from src.services.batch_service import BatchSummary
from src.utils.image_utils import QualityDiagnostics

MIN_RECOMMENDED_BATCH_SIZE = 20


@dataclass
class DriftReport:
    batch_size: int
    sample_size_warning: str | None
    mean_foreground_ratio: float
    mean_contrast: float
    mean_brightness: float
    predicted_class_distribution: dict[str, int]
    uncertainty_distribution: dict[str, int]
    ood_rate: float
    preprocessing_failure_rate: float
    low_confidence_rate: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _class_balance_note(distribution: dict[str, int], total: int) -> str:
    if total == 0:
        return "No successful predictions to assess class balance."
    expected = total / 10.0
    max_dev = max(abs(v - expected) for v in distribution.values()) if distribution else 0
    if max_dev > expected * 1.5:
        return (
            "The predicted-class distribution is noticeably uneven compared to a uniform "
            "reference (MNIST's own classes are roughly balanced). This may reflect the "
            "actual digits submitted, or a systematic preprocessing/model bias worth checking."
        )
    return "The predicted-class distribution is broadly consistent with a balanced reference."


def compute_drift_report(
    summary: BatchSummary,
    quality_diagnostics: list[QualityDiagnostics],
    uncertainty_categories: list[str],
    ood_statuses: list[str],
    mean_brightness_values: list[float] | None = None,
) -> DriftReport:
    """Compute a plain-language drift report from a processed batch."""
    total = summary.files_processed
    warning = None
    if total < MIN_RECOMMENDED_BATCH_SIZE:
        warning = (
            f"Only {total} image(s) were analyzed. Drift indicators are noisy below "
            f"~{MIN_RECOMMENDED_BATCH_SIZE} images and should be treated as illustrative, not conclusive."
        )

    fg_ratios = [q.foreground_ratio for q in quality_diagnostics] or [0.0]
    contrasts = [q.contrast for q in quality_diagnostics] or [0.0]

    uncertainty_dist: dict[str, int] = {}
    for cat in uncertainty_categories:
        uncertainty_dist[cat] = uncertainty_dist.get(cat, 0) + 1

    ood_count = sum(1 for s in ood_statuses if s == "possibly_out_of_distribution")
    ood_rate = ood_count / total if total else 0.0
    low_conf_rate = summary.low_confidence_count / total if total else 0.0
    failure_rate = summary.failed / total if total else 0.0

    notes = [_class_balance_note(summary.class_distribution, summary.successful)]
    if ood_rate > 0.3:
        notes.append(
            "A high fraction of this batch looks unlike MNIST-style input to the model's "
            "heuristics. This can mean many non-digit images were submitted, or genuine "
            "domain shift (e.g. camera photos vs. clean scans)."
        )
    if failure_rate > 0.2:
        notes.append(
            "A high fraction of files failed validation/preprocessing. Check for corrupted "
            "files, unsupported formats, or oversized uploads."
        )

    return DriftReport(
        batch_size=total,
        sample_size_warning=warning,
        mean_foreground_ratio=float(np.mean(fg_ratios)),
        mean_contrast=float(np.mean(contrasts)),
        mean_brightness=float(np.mean(mean_brightness_values)) if mean_brightness_values else 0.0,
        predicted_class_distribution=summary.class_distribution,
        uncertainty_distribution=uncertainty_dist,
        ood_rate=ood_rate,
        preprocessing_failure_rate=failure_rate,
        low_confidence_rate=low_conf_rate,
        notes=notes,
    )
