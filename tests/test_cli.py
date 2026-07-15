"""CLI tests. Skipped automatically if no trained model artifacts exist."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from cli.predict import main
from src.utils.paths import MODEL_FILE

pytestmark = pytest.mark.skipif(not MODEL_FILE.exists(), reason="Requires trained model artifacts.")


@pytest.fixture
def digit_image_path(tmp_path):
    arr = np.full((40, 40), 200, dtype=np.uint8)
    path = tmp_path / "digit.png"
    Image.fromarray(arr).save(path)
    return path


def test_cli_predict_single_file(digit_image_path, capsys):
    exit_code = main([str(digit_image_path)])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "digit.png" not in out  # filenames are sanitized/hashed, not printed verbatim
    assert "%" in out


def test_cli_predict_json_output(digit_image_path, capsys):
    exit_code = main([str(digit_image_path), "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["ok"] is True
    assert "predicted_class" in payload[0]


def test_cli_predict_top_k(digit_image_path, capsys):
    exit_code = main([str(digit_image_path), "--top-k", "3"])
    assert exit_code == 0


def test_cli_missing_path_returns_exit_code_2(capsys):
    exit_code = main(["/nonexistent/path/digit.png"])
    assert exit_code == 2


def test_cli_recursive_directory(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    arr = np.full((40, 40), 200, dtype=np.uint8)
    Image.fromarray(arr).save(sub / "a.png")
    exit_code = main([str(tmp_path), "--recursive", "--json"])
    assert exit_code == 0
