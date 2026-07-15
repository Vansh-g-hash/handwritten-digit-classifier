"""PDF report generation via ReportLab.

Reports are built entirely in memory (a :class:`io.BytesIO` buffer) — no
temporary files are written to disk, and the original uploaded image is
never embedded unless the caller explicitly passes it in.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
)
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.constants import APP_NAME, LIMITATIONS_SUMMARY
from src.schemas import PredictionResult
from src.services.batch_service import BatchSummary

_STYLES = getSampleStyleSheet()


def _array_to_rl_image(arr: np.ndarray, size_inches: float = 1.5) -> RLImage:
    img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype("uint8"))
    if img.mode != "L":
        img = img.convert("L")
    img = img.resize((256, 256), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=size_inches * inch, height=size_inches * inch)


def build_single_prediction_report(
    prediction: PredictionResult,
    model_input: np.ndarray | None = None,
    original_image: np.ndarray | None = None,
    include_original: bool = False,
) -> bytes:
    """Build a single-image prediction PDF report and return the raw bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, title=f"{APP_NAME} Prediction Report")
    story = [
        Paragraph(APP_NAME, _STYLES["Title"]),
        Paragraph("Single-Image Prediction Report", _STYLES["Heading2"]),
        Paragraph(
            f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} &nbsp;|&nbsp; "
            f"Model version: {prediction.model_version}",
            _STYLES["Normal"],
        ),
        Spacer(1, 12),
    ]

    if include_original and original_image is not None:
        story.append(Paragraph("Original input", _STYLES["Heading3"]))
        story.append(_array_to_rl_image(original_image))
        story.append(Spacer(1, 8))

    if model_input is not None:
        story.append(Paragraph("Processed model input (28x28)", _STYLES["Heading3"]))
        story.append(_array_to_rl_image(model_input[..., 0] if model_input.ndim == 3 else model_input))
        story.append(Spacer(1, 12))

    story.append(Paragraph("Prediction", _STYLES["Heading2"]))
    pred_table_data = [
        ["Predicted digit", prediction.predicted_class],
        ["Calibrated confidence", f"{prediction.calibrated_probability * 100:.1f}%"],
        ["Raw softmax confidence", f"{prediction.raw_probability * 100:.1f}%"],
        ["Uncertainty category", prediction.uncertainty.category.replace("_", " ")],
        ["Out-of-distribution status", prediction.uncertainty.ood_status.replace("_", " ")],
        ["Predictive entropy", f"{prediction.uncertainty.entropy:.3f}"],
        ["Confidence margin (1st vs 2nd)", f"{prediction.uncertainty.margin:.3f}"],
        ["Preprocessing time", f"{prediction.preprocessing_ms:.1f} ms"],
        ["Inference time", f"{prediction.inference_ms:.1f} ms"],
    ]
    table = Table(pred_table_data, colWidths=[220, 220])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 12))

    story.append(Paragraph("Top predictions", _STYLES["Heading3"]))
    top_k_rows = [["Rank", "Digit", "Calibrated", "Raw"]]
    for i, tk in enumerate(prediction.top_k, start=1):
        top_k_rows.append(
            [
                str(i),
                tk.class_name,
                f"{tk.calibrated_probability * 100:.1f}%",
                f"{tk.raw_probability * 100:.1f}%",
            ]
        )
    top_k_table = Table(top_k_rows, colWidths=[50, 110, 140, 140])
    top_k_table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(top_k_table)
    story.append(Spacer(1, 16))

    if prediction.preprocessing_warnings:
        story.append(Paragraph("Preprocessing warnings", _STYLES["Heading3"]))
        for w in prediction.preprocessing_warnings:
            story.append(Paragraph(f"- {w}", _STYLES["Normal"]))
        story.append(Spacer(1, 12))

    story.append(Paragraph("Limitations", _STYLES["Heading3"]))
    story.append(
        Paragraph(
            "Softmax confidence is not a guarantee of correctness. " + LIMITATIONS_SUMMARY,
            _STYLES["Normal"],
        )
    )

    doc.build(story)
    return buffer.getvalue()


def build_batch_report(summary: BatchSummary, model_version: str) -> bytes:
    """Build a batch-processing summary PDF report and return the raw bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, title=f"{APP_NAME} Batch Report")
    story = [
        Paragraph(APP_NAME, _STYLES["Title"]),
        Paragraph("Batch Recognition Summary Report", _STYLES["Heading2"]),
        Paragraph(
            f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} &nbsp;|&nbsp; "
            f"Model version: {model_version}",
            _STYLES["Normal"],
        ),
        Spacer(1, 12),
    ]

    summary_rows = [
        ["Files processed", str(summary.files_processed)],
        ["Successful predictions", str(summary.successful)],
        ["Failed files", str(summary.failed)],
        ["Low-confidence predictions", str(summary.low_confidence_count)],
    ]
    table = Table(summary_rows, colWidths=[220, 220])
    table.setStyle(
        TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9)])
    )
    story.append(table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("Predicted class distribution", _STYLES["Heading3"]))
    dist_rows = [["Digit", "Count"]] + [[k, str(v)] for k, v in sorted(summary.class_distribution.items())]
    dist_table = Table(dist_rows, colWidths=[110, 110])
    dist_table.setStyle(
        TableStyle(
            [("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke)]
        )
    )
    story.append(dist_table)
    story.append(Spacer(1, 16))

    if summary.rejected_files:
        story.append(Paragraph("Rejected / skipped files", _STYLES["Heading3"]))
        for msg in summary.rejected_files[:30]:
            story.append(Paragraph(f"- {msg}", _STYLES["Normal"]))
        story.append(Spacer(1, 12))

    story.append(Paragraph("Limitations", _STYLES["Heading3"]))
    story.append(Paragraph(LIMITATIONS_SUMMARY, _STYLES["Normal"]))

    doc.build(story)
    return buffer.getvalue()
