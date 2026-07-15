"""PDF/JSON/CSV report generation tests."""

from __future__ import annotations

import numpy as np

from src.models.inference import predict_single
from src.services.batch_service import BatchItemResult, BatchSummary
from src.services.export_service import batch_summary_to_csv, batch_summary_to_json
from src.services.report_service import build_batch_report, build_single_prediction_report


def test_single_prediction_pdf_report_generation(tiny_model):
    x = np.zeros((28, 28, 1), dtype="float32")
    prediction = predict_single(tiny_model, x, temperature=1.0, model_version="test")
    pdf_bytes = build_single_prediction_report(prediction, model_input=x)
    assert pdf_bytes[:4] == b"%PDF"
    assert len(pdf_bytes) > 500


def test_batch_pdf_report_generation():
    summary = BatchSummary(
        items=[BatchItemResult(display_name="a.png", ok=True, predicted_class="3", top_confidence=0.9)],
        files_processed=1,
        successful=1,
        class_distribution={"3": 1},
    )
    pdf_bytes = build_batch_report(summary, "test-version")
    assert pdf_bytes[:4] == b"%PDF"


def test_batch_summary_csv_formula_injection_protection():
    summary = BatchSummary(
        items=[BatchItemResult(display_name="=cmd|calc", ok=False, error="=1+1")],
        files_processed=1,
        failed=1,
    )
    csv_text = batch_summary_to_csv(summary)
    assert "'=cmd|calc" in csv_text
    assert "'=1+1" in csv_text


def test_batch_summary_json_roundtrip():
    import json

    summary = BatchSummary(
        items=[BatchItemResult(display_name="a.png", ok=True, predicted_class="7", top_confidence=0.8)],
        files_processed=1,
        successful=1,
        class_distribution={"7": 1},
    )
    payload = json.loads(batch_summary_to_json(summary))
    assert payload["files_processed"] == 1
    assert payload["items"][0]["predicted_class"] == "7"
