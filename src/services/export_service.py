"""CSV/JSON export helpers with formula-injection protection."""

from __future__ import annotations

import csv
import io
import json

from src.services.batch_service import BatchSummary
from src.utils.security import sanitize_csv_cell


def batch_summary_to_csv(summary: BatchSummary) -> str:
    """Render a :class:`BatchSummary` as CSV text, safe against formula injection."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "filename",
            "status",
            "predicted_class",
            "top_confidence",
            "second_class",
            "second_confidence",
            "uncertainty_category",
            "ood_status",
            "error",
        ]
    )
    for item in summary.items:
        writer.writerow(
            [
                sanitize_csv_cell(item.display_name),
                "ok" if item.ok else "failed",
                sanitize_csv_cell(item.predicted_class or ""),
                f"{item.top_confidence:.4f}" if item.top_confidence is not None else "",
                sanitize_csv_cell(item.second_class or ""),
                f"{item.second_confidence:.4f}" if item.second_confidence is not None else "",
                sanitize_csv_cell(item.uncertainty_category or ""),
                sanitize_csv_cell(item.ood_status or ""),
                sanitize_csv_cell(item.error or ""),
            ]
        )
    return buffer.getvalue()


def batch_summary_to_json(summary: BatchSummary) -> str:
    payload = {
        "files_processed": summary.files_processed,
        "successful": summary.successful,
        "failed": summary.failed,
        "class_distribution": summary.class_distribution,
        "low_confidence_count": summary.low_confidence_count,
        "rejected_files": summary.rejected_files,
        "items": [
            {
                "filename": item.display_name,
                "ok": item.ok,
                "predicted_class": item.predicted_class,
                "top_confidence": item.top_confidence,
                "second_class": item.second_class,
                "second_confidence": item.second_confidence,
                "uncertainty_category": item.uncertainty_category,
                "ood_status": item.ood_status,
                "error": item.error,
            }
            for item in summary.items
        ],
    }
    return json.dumps(payload, indent=2)
