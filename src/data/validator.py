"""Upload-time and image-quality validation.

This module decides whether an uploaded file is safe and sensible to run
through the model at all — before any inference happens. It never raises
raw exceptions to callers; every failure mode is returned as a structured
:class:`ValidationResult` so the UI can show an actionable message instead
of a traceback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.config import CONFIG
from src.utils.image_utils import (
    QualityDiagnostics,
    UnsupportedImageError,
    compute_quality_diagnostics,
    load_image_safely,
    to_grayscale_flat,
)


@dataclass
class ValidationResult:
    is_valid: bool
    gray: np.ndarray | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    diagnostics: QualityDiagnostics | None = None


def validate_extension(filename: str) -> bool:
    suffix = Path(filename).suffix.lower()
    return suffix in CONFIG.upload.allowed_extensions


def validate_upload(data: bytes, filename: str = "upload") -> ValidationResult:
    """Validate raw uploaded bytes end-to-end and return a grayscale array if valid."""
    errors: list[str] = []
    warnings: list[str] = []

    if not validate_extension(filename):
        errors.append(
            f"Unsupported file extension. Allowed types: " f"{', '.join(CONFIG.upload.allowed_extensions)}."
        )
        return ValidationResult(is_valid=False, errors=errors)

    try:
        img = load_image_safely(data)
    except UnsupportedImageError as exc:
        errors.append(str(exc))
        return ValidationResult(is_valid=False, errors=errors)

    declared_ext = Path(filename).suffix.lower().lstrip(".")
    detected_fmt = (img.format or "").lower()
    ext_alias = {"jpg": "jpeg"}
    if ext_alias.get(declared_ext, declared_ext) != detected_fmt:
        warnings.append(
            f"The file extension (.{declared_ext}) does not match the detected "
            f"image format ({detected_fmt or 'unknown'}); proceeding using the "
            f"actual detected format."
        )

    gray_img = to_grayscale_flat(img)
    gray = np.array(gray_img, dtype=np.float32)

    diagnostics = compute_quality_diagnostics(gray)
    warnings.extend(diagnostics.warnings())

    return ValidationResult(
        is_valid=True, gray=gray, errors=errors, warnings=warnings, diagnostics=diagnostics
    )


def looks_like_multiple_digits(binary_mask: np.ndarray, min_component_area: int = 15) -> int:
    """Rough connected-component count, used to warn about multi-digit uploads.

    Returns the number of foreground connected components found. This is a
    heuristic used only to *warn* the user — it is not a segmentation
    algorithm (that lives in the experimental multi-digit mode).
    """
    import cv2

    mask_u8 = (binary_mask > 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    count = 0
    for i in range(1, num_labels):  # skip background label 0
        if stats[i, cv2.CC_STAT_AREA] >= min_component_area:
            count += 1
    return count
