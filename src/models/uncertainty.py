"""Uncertainty and out-of-distribution (OOD) heuristics.

Nothing here claims to be a formally validated OOD detector — it combines
a few cheap, dependency-light signals (calibrated max probability,
predictive entropy, top-k spread, and basic input-quality diagnostics) into
a cautious three-way label. See docs/LIMITATIONS.md for what this does and
does not guarantee.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from src.config import CONFIG
from src.constants import OOD_LABELS, UNCERTAINTY_LABELS
from src.utils.image_utils import QualityDiagnostics


@dataclass
class UncertaintyReport:
    entropy: float
    normalized_entropy: float
    margin: float
    top_k_spread: float
    category: str
    ood_status: str
    ood_signals: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


def predictive_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(np.sum(p * np.log(p)) * -1.0)


def confidence_margin(probs: np.ndarray) -> float:
    sorted_probs = np.sort(probs)[::-1]
    return float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else float(sorted_probs[0])


def top_k_spread(probs: np.ndarray, k: int = 3) -> float:
    sorted_probs = np.sort(probs)[::-1][:k]
    return float(sorted_probs.max() - sorted_probs.min())


def assess_uncertainty(
    calibrated_probs: np.ndarray,
    quality: QualityDiagnostics | None = None,
    foreground_ratio: float | None = None,
) -> UncertaintyReport:
    """Combine calibrated-probability signals with input-quality signals
    into a cautious uncertainty + OOD assessment.
    """
    cfg = CONFIG.confidence
    num_classes = len(calibrated_probs)
    max_entropy = float(np.log(num_classes))

    ent = predictive_entropy(calibrated_probs)
    norm_ent = ent / max_entropy if max_entropy > 0 else 0.0
    margin = confidence_margin(calibrated_probs)
    spread = top_k_spread(calibrated_probs)
    max_prob = float(calibrated_probs.max())

    if max_prob >= cfg.low_confidence_threshold and margin >= cfg.uncertain_margin_threshold:
        category = UNCERTAINTY_LABELS[0]  # confident
    elif max_prob >= cfg.low_confidence_threshold * 0.75:
        category = UNCERTAINTY_LABELS[1]  # uncertain
    else:
        category = UNCERTAINTY_LABELS[2]  # low_confidence

    ood_signals: dict[str, float] = {
        "max_calibrated_probability": max_prob,
        "predictive_entropy": ent,
        "normalized_entropy": norm_ent,
    }
    ood_votes = 0
    total_signals = 2

    if max_prob < cfg.ood_max_prob_threshold:
        ood_votes += 1
    if ent > cfg.ood_entropy_threshold:
        ood_votes += 1

    if quality is not None and foreground_ratio is not None:
        total_signals += 2
        ood_signals["foreground_ratio"] = foreground_ratio
        ood_signals["contrast"] = quality.contrast
        if foreground_ratio < 0.01 or foreground_ratio > 0.85:
            ood_votes += 1
        if quality.contrast < 10:
            ood_votes += 1

    vote_fraction = ood_votes / total_signals
    if vote_fraction >= 0.5:
        ood_status = OOD_LABELS[2]  # possibly_out_of_distribution
    elif vote_fraction > 0.0:
        ood_status = OOD_LABELS[1]  # uncertain
    else:
        ood_status = OOD_LABELS[0]  # likely_in_distribution

    return UncertaintyReport(
        entropy=ent,
        normalized_entropy=norm_ent,
        margin=margin,
        top_k_spread=spread,
        category=category,
        ood_status=ood_status,
        ood_signals=ood_signals,
    )
