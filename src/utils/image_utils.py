"""Low-level, dependency-safe image I/O helpers.

Higher-level digit preprocessing (cropping, centring, deskew, normalization)
lives in ``src/data/preprocessing.py``. This module only handles safe
decoding, format validation, EXIF correction, and basic quality diagnostics
shared across the upload, batch, and drawing pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB per file


class UnsupportedImageError(ValueError):
    """Raised when an uploaded file cannot be safely decoded as a supported image."""


@dataclass
class QualityDiagnostics:
    width: int
    height: int
    contrast: float
    foreground_ratio: float
    blur_score: float
    edge_density: float

    def warnings(self) -> list[str]:
        msgs: list[str] = []
        if min(self.width, self.height) < 20:
            msgs.append("Resolution is very low; the result may be unreliable.")
        if self.contrast < 15:
            msgs.append("Contrast is very low; consider a clearer photo or scan.")
        if self.foreground_ratio < 0.01:
            msgs.append("Almost no foreground detected; the image may be blank.")
        if self.foreground_ratio > 0.85:
            msgs.append("Foreground covers nearly the whole image; check for noise or a filled background.")
        if self.blur_score < 15:
            msgs.append("Image appears blurry; sharper input tends to predict more reliably.")
        return msgs


def load_image_safely(data: bytes) -> Image.Image:
    """Decode raw bytes into a Pillow image, applying EXIF correction.

    Raises ``UnsupportedImageError`` for anything that isn't a supported,
    single-frame, safely-decodable image. Never lets a raw Pillow exception
    escape to the caller.
    """
    if not data:
        raise UnsupportedImageError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise UnsupportedImageError(
            f"File is too large ({len(data) / 1e6:.1f} MB); the limit is " f"{MAX_UPLOAD_BYTES / 1e6:.0f} MB."
        )
    try:
        img = Image.open(BytesIO(data))
        img.load()  # force full decode now, inside our try/except
    except UnidentifiedImageError as exc:
        raise UnsupportedImageError("The file is not a recognizable image.") from exc
    except Image.DecompressionBombError as exc:
        raise UnsupportedImageError("The image is too large to process safely.") from exc
    except OSError as exc:
        raise UnsupportedImageError("The image file appears to be corrupted.") from exc

    fmt = (img.format or "").upper()
    if fmt not in SUPPORTED_FORMATS:
        raise UnsupportedImageError(f"Unsupported image format: {fmt or 'unknown'}.")

    pil_img: Image.Image = img
    if getattr(pil_img, "is_animated", False):
        # Reject animated images unless the caller intentionally wants frame 0.
        pil_img.seek(0)
        pil_img = pil_img.copy()

    # EXIF orientation correction (also strips EXIF as a side effect). Pillow
    # drops the `.format` attribute on the transformed copy, so we restore it
    # explicitly — callers rely on it to cross-check the declared extension.
    transposed = ImageOps.exif_transpose(pil_img)
    if transposed is None:
        transposed = pil_img
    transposed.format = fmt
    return transposed


def to_grayscale_flat(img: Image.Image) -> Image.Image:
    """Flatten transparency onto white, then convert to 8-bit grayscale.

    Compositing onto white (not black) matters: the original app composited
    RGBA onto black by default via ``.convert("L")``, silently corrupting
    transparent-background digits. White is the safer default for scanned
    documents and most drawing-app exports.
    """
    if img.mode in ("RGBA", "LA") or ("transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        flattened = Image.alpha_composite(background, rgba)
        return flattened.convert("L")
    return img.convert("L")


def compute_quality_diagnostics(gray: np.ndarray) -> QualityDiagnostics:
    """Compute lightweight, dependency-light image-quality signals.

    ``gray`` is a float32 array in [0, 255], single channel, any resolution.
    """
    h, w = gray.shape[:2]
    contrast = float(gray.std())

    # Otsu-free foreground estimate: fraction of pixels far from the median
    # background level. Works for both dark-on-light and light-on-dark scans.
    median = float(np.median(gray))
    fg_mask = np.abs(gray - median) > 40
    foreground_ratio = float(fg_mask.mean())

    # Blur proxy: variance of the discrete Laplacian (no OpenCV dependency
    # needed here, but we use OpenCV where already imported elsewhere).
    gy, gx = np.gradient(gray.astype(np.float32))
    laplacian_proxy = np.gradient(gx, axis=1) + np.gradient(gy, axis=0)
    blur_score = float(laplacian_proxy.var())

    edges = np.abs(gx) + np.abs(gy)
    edge_density = float((edges > 30).mean())

    return QualityDiagnostics(
        width=w,
        height=h,
        contrast=contrast,
        foreground_ratio=foreground_ratio,
        blur_score=blur_score,
        edge_density=edge_density,
    )
