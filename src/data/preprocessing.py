"""Canonical digit preprocessing pipeline.

This is the single, shared implementation used by the Draw page, the
Upload page, Batch Recognition, the API, and the CLI. Every consumer must
call :func:`preprocess_digit` rather than reimplementing any of these
steps — the original project's biggest weakness was a single blind
``resize((28, 28))`` with no inversion handling, no cropping, and no
centring, and that mistake should not be repeatable by accident.

Pipeline stages (each one is kept in the returned ``PreprocessResult`` so
the UI can show a step-by-step visualization):

    1. grayscale       - flatten transparency onto white, convert to 8-bit
    2. inverted        - auto-detect + correct polarity to MNIST convention
                         (white digit, black background)
    3. binarized       - Otsu threshold, for locating foreground pixels
    4. cropped         - bounding-box crop around the foreground
    5. resized         - aspect-ratio-preserving resize into a 20x20 box
    6. centered         - pasted into a 28x28 canvas, shifted to the
                         intensity centre of mass (MNIST's own convention)
    7. deskewed        - optional shear correction via image moments
    8. model_input     - final float32 [0, 1] array, shape (28, 28, 1)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.config import CONFIG

IMAGE_SIZE = CONFIG.preprocessing.image_size  # 28
INNER_BOX = 20  # MNIST digits are normalized into a 20x20 box, centred in 28x28


@dataclass
class PreprocessResult:
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    model_input: np.ndarray | None = None  # shape (28, 28, 1), float32 in [0, 1]
    warnings: list[str] = field(default_factory=list)
    was_inverted: bool = False
    is_blank: bool = False
    bounding_box: tuple[int, int, int, int] | None = None  # x, y, w, h in source coords
    foreground_ratio: float = 0.0
    center_of_mass_shift: tuple[float, float] = (0.0, 0.0)
    deskew_angle_deg: float = 0.0


def _to_uint8(gray: np.ndarray) -> np.ndarray:
    return np.clip(gray, 0, 255).astype(np.uint8)


def detect_and_fix_inversion(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Ensure the digit is bright-on-dark (MNIST convention).

    Heuristic: compare mean intensity of a thin border strip (assumed
    background) against the overall image mean. If the border is brighter
    than the interior, the image is dark-digit-on-light-background and we
    invert it. This is a heuristic, not a certainty — see docs/PREPROCESSING.md.
    """
    h, w = gray.shape
    border = np.concatenate(
        [
            gray[0 : max(1, h // 12), :].ravel(),
            gray[-max(1, h // 12) :, :].ravel(),
            gray[:, 0 : max(1, w // 12)].ravel(),
            gray[:, -max(1, w // 12) :].ravel(),
        ]
    )
    border_mean = float(border.mean())
    overall_mean = float(gray.mean())

    if border_mean > overall_mean:
        return 255.0 - gray, True
    return gray, False


def _otsu_binary(gray_u8: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _manual_binary(gray_u8: np.ndarray, threshold: int) -> np.ndarray:
    _, binary = cv2.threshold(gray_u8, threshold, 255, cv2.THRESH_BINARY)
    return binary


def _bounding_box(binary: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return x0, y0, (x1 - x0 + 1), (y1 - y0 + 1)


def _deskew(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Correct horizontal shear using the second-order image moment.

    Uses the classic MNIST-style moment-based deskew: the affine shear
    factor is derived from ``mu11 / mu02`` of the image treated as a mass
    distribution.
    """
    m = cv2.moments(image)
    if abs(m["mu02"]) < 1e-2:
        return image, 0.0
    skew = m["mu11"] / m["mu02"]
    skew = float(np.clip(skew, -1.0, 1.0))
    size = image.shape[0]
    affine = np.array([[1, skew, -0.5 * size * skew], [0, 1, 0]], dtype=np.float32)
    deskewed = cv2.warpAffine(  # type: ignore[call-overload]
        image, affine, (size, size), flags=cv2.INTER_LINEAR, borderValue=0
    )
    angle_deg = float(np.degrees(np.arctan(skew)))
    return deskewed, angle_deg


def preprocess_digit(
    gray_u8: np.ndarray,
    *,
    manual_invert: bool | None = None,
    manual_threshold: int | None = None,
    deskew: bool = True,
) -> PreprocessResult:
    """Run the full canonical pipeline on an 8-bit grayscale array.

    Parameters
    ----------
    gray_u8:
        2-D uint8 array, arbitrary resolution, grayscale (background can be
        either polarity — this function figures that out).
    manual_invert:
        If not ``None``, overrides automatic inversion detection.
    manual_threshold:
        If not ``None``, uses a fixed threshold instead of Otsu.
    deskew:
        Whether to apply moment-based deskewing (can be toggled off for
        educational comparison in the UI).
    """
    result = PreprocessResult()
    gray_u8 = _to_uint8(gray_u8)
    result.stages["grayscale"] = gray_u8.copy()

    if manual_invert is None:
        fixed, was_inverted = detect_and_fix_inversion(gray_u8.astype(np.float32))
    else:
        was_inverted = manual_invert
        fixed = (255.0 - gray_u8.astype(np.float32)) if manual_invert else gray_u8.astype(np.float32)
    fixed_u8 = _to_uint8(fixed)
    result.was_inverted = was_inverted
    result.stages["inverted"] = fixed_u8.copy()

    if manual_threshold is not None:
        binary = _manual_binary(fixed_u8, manual_threshold)
    else:
        binary = _otsu_binary(fixed_u8)
    result.stages["binarized"] = binary.copy()

    foreground_ratio = float((binary > 0).mean())
    result.foreground_ratio = foreground_ratio

    bbox = _bounding_box(binary)
    result.bounding_box = bbox

    min_fg_pixels = CONFIG.preprocessing.min_foreground_pixels
    if bbox is None or int((binary > 0).sum()) < min_fg_pixels:
        result.is_blank = True
        result.warnings.append(
            "The image appears blank or has almost no visible strokes. "
            "Try drawing a bolder digit or increasing contrast."
        )
        result.stages["cropped"] = fixed_u8.copy()
        result.stages["resized"] = np.zeros((INNER_BOX, INNER_BOX), dtype=np.uint8)
        result.stages["centered"] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        result.stages["deskewed"] = result.stages["centered"].copy()
        result.model_input = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 1), dtype=np.float32)
        return result

    x, y, w, h = bbox
    h_img, w_img = binary.shape
    touches_all_borders = x <= 1 and y <= 1 and (x + w) >= w_img - 1 and (y + h) >= h_img - 1
    if touches_all_borders:
        result.warnings.append(
            "The drawing touches every edge of the canvas; it may be cropped or the "
            "framing may be ambiguous."
        )
    if foreground_ratio < 0.005:
        result.warnings.append("The drawing is very faint; the model may be uncertain.")
    if w < 4 or h < 4:
        result.warnings.append("The detected digit is extremely small; consider drawing larger.")

    pad = max(1, int(round(CONFIG.preprocessing.padding_ratio * max(w, h))))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(w_img, x + w + pad)
    y1 = min(h_img, y + h + pad)
    cropped = fixed_u8[y0:y1, x0:x1]
    result.stages["cropped"] = cropped.copy()

    # Aspect-ratio-preserving resize into a 20x20 box (never blindly stretch).
    ch, cw = cropped.shape
    scale = INNER_BOX / max(ch, cw)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=interp)
    result.stages["resized"] = resized.copy()

    # Paste into a 28x28 canvas, initially geometrically centred.
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    off_x = (IMAGE_SIZE - new_w) // 2
    off_y = (IMAGE_SIZE - new_h) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = resized

    # Re-centre using intensity centre of mass (MNIST's own convention),
    # not just the geometric bounding-box centre.
    m = cv2.moments(canvas)
    if m["m00"] > 0:
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
        shift_x = float(np.clip(round(IMAGE_SIZE / 2.0 - cx), -4, 4))
        shift_y = float(np.clip(round(IMAGE_SIZE / 2.0 - cy), -4, 4))
        translation = np.array([[1, 0, shift_x], [0, 1, shift_y]], dtype=np.float32)
        centered = cv2.warpAffine(  # type: ignore[call-overload]
            canvas, translation, (IMAGE_SIZE, IMAGE_SIZE), flags=cv2.INTER_LINEAR, borderValue=0
        )
        result.center_of_mass_shift = (shift_x, shift_y)
    else:
        centered = canvas
    result.stages["centered"] = centered.copy()

    if deskew:
        deskewed, angle = _deskew(centered)
        result.deskew_angle_deg = angle
    else:
        deskewed, angle = centered, 0.0
    result.stages["deskewed"] = deskewed.copy()

    model_input = deskewed.astype(np.float32) / 255.0
    result.model_input = model_input.reshape(IMAGE_SIZE, IMAGE_SIZE, 1)
    return result


def batch_to_model_input(images: list[np.ndarray]) -> np.ndarray:
    """Stack a list of (28, 28, 1) float32 arrays into a model-ready batch."""
    return np.stack(images, axis=0).astype(np.float32)
