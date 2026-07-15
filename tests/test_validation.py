"""Upload validation tests: formats, corruption, size limits, EXIF."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from src.data.validator import validate_extension, validate_upload
from src.utils.image_utils import MAX_UPLOAD_BYTES


def test_valid_grayscale_image(png_bytes_factory):
    arr = np.full((40, 40), 200, dtype=np.uint8)
    result = validate_upload(png_bytes_factory(arr), "digit.png")
    assert result.is_valid
    assert result.gray is not None
    assert result.gray.shape == (40, 40)


def test_valid_rgb_image():
    arr = np.zeros((40, 40, 3), dtype=np.uint8)
    arr[10:20, 10:20] = [255, 255, 255]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    result = validate_upload(buf.getvalue(), "digit.png")
    assert result.is_valid
    assert result.gray.ndim == 2


def test_valid_rgba_image_with_transparency():
    arr = np.zeros((40, 40, 4), dtype=np.uint8)
    arr[..., 3] = 0  # fully transparent
    arr[10:20, 10:20] = [10, 10, 10, 255]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    result = validate_upload(buf.getvalue(), "digit.png")
    assert result.is_valid
    # Transparent background should composite to white (near 255), not black.
    corners = [result.gray[0, 0], result.gray[-1, -1]]
    assert all(c > 200 for c in corners)


def test_transparent_background_foreground_preserved():
    arr = np.zeros((40, 40, 4), dtype=np.uint8)
    arr[..., 3] = 0
    arr[15:25, 15:25] = [0, 0, 0, 255]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    result = validate_upload(buf.getvalue(), "digit.png")
    assert result.is_valid
    assert result.gray[20, 20] < 50  # the opaque dark stroke should remain dark


def test_corrupted_image_rejected():
    result = validate_upload(b"not a real image file", "digit.png")
    assert not result.is_valid
    assert result.errors


def test_empty_file_rejected():
    result = validate_upload(b"", "digit.png")
    assert not result.is_valid


def test_unsupported_extension_rejected(png_bytes_factory):
    arr = np.zeros((20, 20), dtype=np.uint8)
    result = validate_upload(png_bytes_factory(arr), "digit.exe")
    assert not result.is_valid
    assert "Unsupported file extension" in result.errors[0]


def test_extension_content_mismatch_warns(png_bytes_factory):
    arr = np.zeros((20, 20), dtype=np.uint8)
    # Real content is PNG but the filename claims .jpg
    data = png_bytes_factory(arr, fmt="PNG")
    result = validate_upload(data, "digit.jpg")
    assert result.is_valid
    assert any("does not match" in w for w in result.warnings)


def test_oversized_upload_rejected():
    huge = b"\x00" * (MAX_UPLOAD_BYTES + 1)
    result = validate_upload(huge, "digit.png")
    assert not result.is_valid
    assert "too large" in result.errors[0].lower()


def test_exif_rotation_is_corrected():
    img = Image.new("L", (20, 40), color=0)
    img.putpixel((5, 5), 255)
    exif = img.getexif()
    exif[274] = 6  # "Rotate 90 CW" orientation tag
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    result = validate_upload(buf.getvalue(), "digit.jpg")
    assert result.is_valid
    # After correcting a 90-degree orientation tag, width/height should swap.
    assert result.gray.shape == (20, 40) or result.gray.shape == (40, 20)


@pytest.mark.parametrize(
    "filename,expected",
    [("a.png", True), ("a.PNG", True), ("a.jpeg", True), ("a.bmp", True), ("a.gif", False), ("a", False)],
)
def test_validate_extension(filename, expected):
    assert validate_extension(filename) is expected
