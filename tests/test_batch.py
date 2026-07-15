"""Batch and ZIP-safety tests using a tiny fixture model (no real artifacts required)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.models.registry import LoadedModel
from src.services.batch_service import process_batch_files, process_zip_upload
from src.services.prediction_service import PredictionService
from src.utils.security import safe_extract_zip


@pytest.fixture
def service(tiny_model):
    loaded = LoadedModel(
        model=tiny_model,
        metadata={"model_version": "test"},
        metrics={},
        calibration={"temperature": 1.0},
        class_names=[str(i) for i in range(10)],
    )
    return PredictionService(loaded)


def test_batch_prediction_all_valid(service, png_bytes_factory):
    arr = np.full((30, 30), 200, dtype=np.uint8)
    files = [("a.png", png_bytes_factory(arr)), ("b.png", png_bytes_factory(arr))]
    summary = process_batch_files(service, files)
    assert summary.files_processed == 2
    assert summary.successful == 2
    assert summary.failed == 0


def test_mixed_valid_invalid_batch(service, png_bytes_factory):
    valid_arr = np.full((30, 30), 200, dtype=np.uint8)
    files = [("a.png", png_bytes_factory(valid_arr)), ("b.png", b"not an image")]
    summary = process_batch_files(service, files)
    assert summary.files_processed == 2
    assert summary.successful == 1
    assert summary.failed == 1
    assert any(not item.ok for item in summary.items)


def test_safe_zip_extraction(tmp_path: Path, png_bytes_factory):
    arr = np.full((30, 30), 200, dtype=np.uint8)
    zip_path = tmp_path / "test.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("digit1.png", png_bytes_factory(arr))
        zf.writestr("digit2.png", png_bytes_factory(arr))

    result = safe_extract_zip(zip_path, tmp_path / "out")
    assert len(result.extracted_files) == 2


def test_zip_traversal_attack_rejected(tmp_path: Path):
    zip_path = tmp_path / "evil.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("../../etc/passwd.png", b"fake")
    # Our extractor flattens filenames (ignoring directory components), so a
    # traversal attempt should never land outside the destination directory.
    result = safe_extract_zip(zip_path, tmp_path / "out")
    for f in result.extracted_files:
        assert (tmp_path / "out") in f.resolve().parents


def test_nested_archive_rejected(tmp_path: Path):
    inner_zip = tmp_path / "inner.zip"
    with zipfile.ZipFile(inner_zip, "w") as zf:
        zf.writestr("a.png", b"fake")

    outer_zip = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer_zip, "w") as zf:
        zf.write(inner_zip, arcname="nested.zip")

    result = safe_extract_zip(outer_zip, tmp_path / "out")
    assert len(result.extracted_files) == 0
    assert any("nested.zip" in s for s in result.skipped_files)


def test_zip_upload_end_to_end(service, png_bytes_factory):
    import io

    arr = np.full((30, 30), 200, dtype=np.uint8)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.png", png_bytes_factory(arr))
        zf.writestr("b.png", png_bytes_factory(arr))
    summary = process_zip_upload(service, buf.getvalue())
    assert summary.files_processed == 2
    assert summary.successful == 2
