"""Batch and ZIP image processing with strict safety limits.

Handles the file-count/size limits, safe ZIP extraction (via
``src/utils/security.py``), per-file error isolation (one bad file never
aborts the batch), and aggregate summary statistics used by the Batch
Recognition page.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from src.config import CONFIG
from src.services.prediction_service import PredictionService
from src.utils.logging import get_logger, sanitize_filename
from src.utils.security import UnsafeArchiveError, cleanup_dir, safe_extract_zip

logger = get_logger(__name__)


@dataclass
class BatchItemResult:
    display_name: str
    ok: bool
    predicted_class: str | None = None
    top_confidence: float | None = None
    second_class: str | None = None
    second_confidence: float | None = None
    uncertainty_category: str | None = None
    ood_status: str | None = None
    error: str | None = None


@dataclass
class BatchSummary:
    items: list[BatchItemResult] = field(default_factory=list)
    files_processed: int = 0
    successful: int = 0
    failed: int = 0
    class_distribution: dict[str, int] = field(default_factory=dict)
    low_confidence_count: int = 0
    rejected_files: list[str] = field(default_factory=list)


def _process_one(service: PredictionService, data: bytes, display_name: str) -> BatchItemResult:
    outcome = service.predict_from_bytes(data, display_name)
    if not outcome.ok or outcome.prediction is None:
        errs = "; ".join(outcome.errors or ["Unknown validation error."])
        return BatchItemResult(display_name=display_name, ok=False, error=errs)

    pred = outcome.prediction
    second = pred.top_k[1] if len(pred.top_k) > 1 else None
    return BatchItemResult(
        display_name=display_name,
        ok=True,
        predicted_class=pred.predicted_class,
        top_confidence=pred.calibrated_probability,
        second_class=second.class_name if second else None,
        second_confidence=second.calibrated_probability if second else None,
        uncertainty_category=pred.uncertainty.category,
        ood_status=pred.uncertainty.ood_status,
    )


def process_batch_files(service: PredictionService, files: list[tuple[str, bytes]]) -> BatchSummary:
    """Process a list of (filename, bytes) pairs, isolating per-file failures."""
    summary = BatchSummary()
    max_files = CONFIG.upload.max_batch_files
    truncated = files[:max_files]
    if len(files) > max_files:
        summary.rejected_files.append(
            f"{len(files) - max_files} file(s) beyond the {max_files}-file limit were skipped."
        )

    for filename, data in truncated:
        display_name = sanitize_filename(filename)
        try:
            item = _process_one(service, data, display_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Batch item failed: %s", type(exc).__name__)
            item = BatchItemResult(display_name=display_name, ok=False, error="Unexpected processing error.")

        summary.items.append(item)
        summary.files_processed += 1
        if item.ok and item.predicted_class is not None:
            summary.successful += 1
            summary.class_distribution[item.predicted_class] = (
                summary.class_distribution.get(item.predicted_class, 0) + 1
            )
            if item.uncertainty_category == "low_confidence":
                summary.low_confidence_count += 1
        else:
            summary.failed += 1

    return summary


def process_zip_upload(service: PredictionService, zip_bytes: bytes) -> BatchSummary:
    """Safely extract a ZIP archive and process every valid image inside it."""
    if len(zip_bytes) > CONFIG.upload.max_zip_bytes:
        summary = BatchSummary()
        summary.rejected_files.append(
            f"ZIP file exceeds the {CONFIG.upload.max_zip_bytes / 1e6:.0f} MB limit."
        )
        return summary

    tmp_root = Path(tempfile.mkdtemp(prefix="digitvision_zip_"))
    try:
        zip_path = tmp_root / "upload.zip"
        zip_path.write_bytes(zip_bytes)
        extract_dir = tmp_root / "extracted"
        try:
            result = safe_extract_zip(zip_path, extract_dir)
        except UnsafeArchiveError as exc:
            summary = BatchSummary()
            summary.rejected_files.append(f"Archive rejected: {exc}")
            return summary

        files = [(p.name, p.read_bytes()) for p in result.extracted_files]
        summary = process_batch_files(service, files)
        if result.skipped_files:
            summary.rejected_files.extend(
                f"Skipped (unsupported or unsafe): {sanitize_filename(name)}"
                for name in result.skipped_files[:20]
            )
        return summary
    finally:
        cleanup_dir(tmp_root)
